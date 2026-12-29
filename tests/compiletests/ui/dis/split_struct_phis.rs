// Test that state of a `for` loop is carried in separate `OpPhi`s and not in one for the whole `Range`,
// which prevents drivers from recognizing the loop counter.
// build-pass
// compile-flags: -C llvm-args=--disassemble-entry=main
// normalize-stderr-test "\n\W*OpLine .*" -> ""
// normalize-stderr-test "\n\W*OpNoLine" -> ""

use spirv_std::spirv;

#[spirv(fragment)]
pub fn main(#[spirv(flat)] count: u32, out: &mut u32) {
    let mut sum = 0;
    for i in 0..count {
        sum += i * i;
    }
    *out = sum;
}
