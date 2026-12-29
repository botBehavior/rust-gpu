//! Split `OpPhi`s of structs into one `OpPhi` per field.
//!
//! State carried around a loop often ends up in a struct, most notably the `Range` of a `for` loop:
//! ```text
//! %range = OpPhi %Range %initial_range %entry %next_range %continue
//! %i = OpCompositeExtract %u32 %range 0
//! ...
//! %next_range = OpCompositeInsert %Range %next_i %range 0
//! ```
//!
//! Not all drivers can see an induction variable in there, and `spirv-opt` doesn't split such
//! `OpPhi`s either. When a driver can't, it also can't tell how many iterations the loop has, which
//! rules out unrolling and everything that depends on it. After this pass, the loop looks like one
//! using plain variables:
//! ```text
//! %i = OpPhi %u32 %initial_i %entry %next_i %continue
//! ```

use super::{apply_rewrite_rules, id};
use rspirv::dr::{Block, Function, Instruction, Module, ModuleHeader, Operand};
use rspirv::spirv::{Op, Word};
use rustc_data_structures::fx::{FxHashMap, FxIndexMap};

pub fn split_struct_phis(module: &mut Module) {
    let structs = splittable_structs(module);
    if structs.is_empty() {
        return;
    }

    let global_defs = module
        .types_global_values
        .iter()
        .filter(|inst| is_struct_def(&structs, inst))
        .map(|inst| (inst.result_id.unwrap(), inst.clone()))
        .collect::<FxHashMap<_, _>>();
    let global_types = value_types(&module.types_global_values);

    let header = module.header.as_mut().unwrap();
    let mut undefs = Undefs::default();
    for func in &mut module.functions {
        // Splitting an invalid `OpPhi` can make it valid, but with the wrong value. Leave it as it is,
        // so that `spirv-val` reports it.
        if !has_valid_phis(&global_types, func) {
            continue;
        }
        split_in_function(header, &structs, &global_defs, &mut undefs, func);
    }
    module.types_global_values.extend(undefs.new);
}

fn value_types<'a>(insts: impl IntoIterator<Item = &'a Instruction>) -> FxHashMap<Word, Word> {
    insts
        .into_iter()
        .filter_map(|inst| Some((inst.result_id?, inst.result_type?)))
        .collect()
}

/// Whether incoming values of all `OpPhi`s have the same type as the `OpPhi` itself.
fn has_valid_phis(global_types: &FxHashMap<Word, Word>, func: &Function) -> bool {
    let types = value_types(func.all_inst_iter());
    func.all_inst_iter()
        .filter(|inst| inst.class.opcode == Op::Phi)
        .all(|phi| {
            phi.operands.iter().step_by(2).all(|value| {
                let value = value.unwrap_id_ref();
                types.get(&value).or_else(|| global_types.get(&value)) == phi.result_type.as_ref()
            })
        })
}

/// Structs for which `OpPhi`s can be split, together with types of their fields.
fn splittable_structs(module: &Module) -> FxHashMap<Word, Vec<Word>> {
    let mut structs = FxHashMap::default();
    // Whether a type can be used in an `OpPhi` without additional capabilities, which is not the case
    // for pointers. Types are always defined before they are used (other than through pointers).
    let mut can_be_phi = FxHashMap::default();
    for inst in &module.types_global_values {
        let Some(ty) = inst.result_id else {
            continue;
        };
        let allowed = |operand: &Operand| can_be_phi.get(&operand.unwrap_id_ref()) == Some(&true);
        let allowed = match inst.class.opcode {
            Op::TypeBool | Op::TypeInt | Op::TypeFloat => true,
            Op::TypeVector | Op::TypeMatrix | Op::TypeArray => allowed(&inst.operands[0]),
            Op::TypeStruct => inst.operands.iter().all(allowed),
            _ => continue,
        };
        can_be_phi.insert(ty, allowed);
        if allowed && inst.class.opcode == Op::TypeStruct && !inst.operands.is_empty() {
            let fields = inst.operands.iter().map(Operand::unwrap_id_ref).collect();
            structs.insert(ty, fields);
        }
    }
    structs
}

/// Whether `inst` is something `resolve` can look through.
fn is_struct_def(structs: &FxHashMap<Word, Vec<Word>>, inst: &Instruction) -> bool {
    match inst.class.opcode {
        Op::CompositeConstruct | Op::CompositeInsert | Op::ConstantComposite | Op::Undef => inst
            .result_type
            .is_some_and(|result_type| structs.contains_key(&result_type)),
        _ => false,
    }
}

/// New `OpUndef`s, one for each type.
#[derive(Default)]
struct Undefs {
    by_type: FxHashMap<Word, Word>,
    new: Vec<Instruction>,
}

impl Undefs {
    fn get(&mut self, header: &mut ModuleHeader, ty: Word) -> Word {
        *self.by_type.entry(ty).or_insert_with(|| {
            let undef = id(header);
            self.new
                .push(Instruction::new(Op::Undef, Some(ty), Some(undef), vec![]));
            undef
        })
    }
}

/// Find where the part of `composite` at `indices` comes from.
///
/// Returns another composite and indices into it, with no indices left if it is a value on its own.
/// The result is always available wherever `composite` is.
fn resolve(
    defs: &FxHashMap<Word, Instruction>,
    global_defs: &FxHashMap<Word, Instruction>,
    mut composite: Word,
    mut indices: &[u32],
) -> (Word, Vec<u32>) {
    while let [field, nested @ ..] = indices
        && let Some(def) = defs.get(&composite).or_else(|| global_defs.get(&composite))
    {
        match def.class.opcode {
            // Unlike with vectors, there is always exactly one operand for each field of a struct
            Op::CompositeConstruct | Op::ConstantComposite => {
                composite = def.operands[*field as usize].unwrap_id_ref();
                indices = nested;
            }
            Op::CompositeInsert => {
                let mut inserted_at = def.operands[2..].iter().map(Operand::unwrap_literal_bit32);
                let mut remaining = indices;
                let unrelated = loop {
                    match (inserted_at.next(), remaining) {
                        (None, _) => break false,
                        // Only a part of the requested value was replaced
                        (Some(_), []) => return (composite, indices.to_vec()),
                        (Some(inserted), [index, rest @ ..]) => {
                            if inserted != *index {
                                break true;
                            }
                            remaining = rest;
                        }
                    }
                };
                if unrelated {
                    composite = def.operands[1].unwrap_id_ref();
                } else {
                    composite = def.operands[0].unwrap_id_ref();
                    indices = remaining;
                }
            }
            _ => break,
        }
    }
    (composite, indices.to_vec())
}

fn extract(ty: Word, result: Word, composite: Word, indices: &[u32]) -> Instruction {
    Instruction::new(
        Op::CompositeExtract,
        Some(ty),
        Some(result),
        std::iter::once(Operand::IdRef(composite))
            .chain(indices.iter().copied().map(Operand::LiteralBit32))
            .collect(),
    )
}

fn split_in_function(
    header: &mut ModuleHeader,
    structs: &FxHashMap<Word, Vec<Word>>,
    global_defs: &FxHashMap<Word, Instruction>,
    undefs: &mut Undefs,
    func: &mut Function,
) {
    let is_struct_phi = |inst: &Instruction| {
        inst.class.opcode == Op::Phi && structs.contains_key(&inst.result_type.unwrap())
    };
    if !func.all_inst_iter().any(is_struct_phi) {
        return;
    }

    let mut defs = func
        .all_inst_iter()
        .filter(|inst| is_struct_def(structs, inst))
        .map(|inst| (inst.result_id.unwrap(), inst.clone()))
        .collect::<FxHashMap<_, _>>();

    // Fields can be structs too, in which case their `OpPhi`s are split in the next iteration
    loop {
        // Replace all `OpPhi`s first, so that values which come from other `OpPhi`s (or the same one)
        // can be resolved to their fields regardless of the order
        let mut phis = vec![];
        for (block_index, block) in func.blocks.iter_mut().enumerate() {
            let mut constructs = vec![];
            block.instructions.retain(|phi| {
                if !is_struct_phi(phi) {
                    return true;
                }
                let fields = structs[&phi.result_type.unwrap()]
                    .iter()
                    .map(|&ty| (ty, id(header)))
                    .collect::<Vec<_>>();
                // The struct itself might still be needed, it is removed by DCE otherwise
                let construct = Instruction::new(
                    Op::CompositeConstruct,
                    phi.result_type,
                    phi.result_id,
                    fields.iter().map(|&(_, id)| Operand::IdRef(id)).collect(),
                );
                defs.insert(phi.result_id.unwrap(), construct.clone());
                constructs.push(construct);
                phis.push((block_index, phi.operands.clone(), fields));
                false
            });
            let after_phis = after_phis(block);
            block
                .instructions
                .splice(after_phis..after_phis, constructs);
        }
        if phis.is_empty() {
            break;
        }

        // Fields which had to be extracted at the end of the block with a specific label
        let mut extracts = FxIndexMap::<(Word, Word, Vec<u32>), (Word, Word)>::default();
        for (block_index, incoming, fields) in phis {
            let new_phis = (0..).zip(fields).map(|(field, (ty, result))| {
                let (incoming, _) = incoming.as_chunks();
                let operands = incoming
                    .iter()
                    .flat_map(|[value, pred]| {
                        let value = value.unwrap_id_ref();
                        let pred = pred.unwrap_id_ref();
                        let (value, indices) = resolve(&defs, global_defs, value, &[field]);
                        let is_undef = defs
                            .get(&value)
                            .or_else(|| global_defs.get(&value))
                            .is_some_and(|def| def.class.opcode == Op::Undef);
                        let value = if indices.is_empty() {
                            value
                        } else if is_undef {
                            undefs.get(header, ty)
                        } else {
                            extracts
                                .entry((pred, value, indices))
                                .or_insert_with(|| (ty, id(header)))
                                .1
                        };
                        [Operand::IdRef(value), Operand::IdRef(pred)]
                    })
                    .collect();
                Instruction::new(Op::Phi, Some(ty), Some(result), operands)
            });
            let new_phis = new_phis.collect::<Vec<_>>();
            func.blocks[block_index].instructions.splice(0..0, new_phis);
        }

        let mut extracts_by_block = FxHashMap::<Word, Vec<Instruction>>::default();
        for ((pred, composite, indices), (ty, result)) in extracts {
            extracts_by_block
                .entry(pred)
                .or_default()
                .push(extract(ty, result, composite, &indices));
        }
        for block in &mut func.blocks {
            if let Some(extracts) = extracts_by_block.remove(&block.label_id().unwrap()) {
                let before_terminator = before_terminator(block);
                block
                    .instructions
                    .splice(before_terminator..before_terminator, extracts);
            }
        }
    }

    // Use fields directly
    let mut rewrite_rules = FxHashMap::default();
    for inst in func.all_inst_iter_mut() {
        if inst.class.opcode != Op::CompositeExtract {
            continue;
        }
        let composite = inst.operands[0].unwrap_id_ref();
        let indices = inst.operands[1..]
            .iter()
            .map(Operand::unwrap_literal_bit32)
            .collect::<Vec<_>>();
        let (new_composite, new_indices) = resolve(&defs, global_defs, composite, &indices);
        if new_indices.is_empty() {
            rewrite_rules.insert(inst.result_id.unwrap(), new_composite);
        } else if new_composite != composite {
            *inst = extract(
                inst.result_type.unwrap(),
                inst.result_id.unwrap(),
                new_composite,
                &new_indices,
            );
        }
    }
    for block in &mut func.blocks {
        block.instructions.retain(|inst| {
            !inst
                .result_id
                .is_some_and(|result| rewrite_rules.contains_key(&result))
        });
    }
    apply_rewrite_rules(&rewrite_rules, &mut func.blocks);
}

fn after_phis(block: &Block) -> usize {
    block
        .instructions
        .iter()
        .rposition(|inst| inst.class.opcode == Op::Phi)
        .map_or(0, |last_phi| last_phi + 1)
}

/// Index of the terminator or the merge instruction before it, which have to stay together.
fn before_terminator(block: &Block) -> usize {
    let terminator = block.instructions.len() - 1;
    match terminator.checked_sub(1) {
        Some(merge)
            if matches!(
                block.instructions[merge].class.opcode,
                Op::SelectionMerge | Op::LoopMerge
            ) =>
        {
            merge
        }
        _ => terminator,
    }
}
