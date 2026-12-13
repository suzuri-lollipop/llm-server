fn main() {
    let target = std::env::var("TARGET").unwrap_or_default();
    if !target.contains("x86_64") {
        // Non-x86 targets use the pure Rust fallback; nothing to compile.
        return;
    }
    println!("cargo:rerun-if-changed=kernels/quant_gemv.c");
    println!("cargo:rerun-if-changed=kernels/lk_kernels.h");
    let mut build = cc::Build::new();
    build
        .file("kernels/quant_gemv.c")
        .opt_level(3)
        .flag_if_supported("-fno-math-errno")
        // Portability: the object is compiled for the baseline ISA; every
        // vector function carries its own `target("avx2,fma")` attribute and
        // the Rust side dispatches on runtime CPUID.
        .compile("lk_quant_gemv");
}
