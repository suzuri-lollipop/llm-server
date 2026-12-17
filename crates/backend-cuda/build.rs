// Compile the CUDA kernels with nvcc when a CUDA toolchain is available.
// Without nvcc the crate still builds: every kernel call then returns an
// error at runtime (cfg `cuda_kernels` is what gates the real symbols).

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn find_cuda() -> Option<PathBuf> {
    if let Ok(p) = env::var("CUDA_HOME").or_else(|_| env::var("CUDA_PATH")) {
        let p = PathBuf::from(p);
        if p.join("bin/nvcc").exists() {
            return Some(p);
        }
    }
    let mut candidates: Vec<PathBuf> = std::fs::read_dir("/usr/local")
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .map(|n| n.to_string_lossy().starts_with("cuda"))
                        .unwrap_or(false)
                })
                .collect()
        })
        .unwrap_or_default();
    candidates.sort();
    candidates.reverse();
    candidates.into_iter().find(|p| p.join("bin/nvcc").exists())
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(cuda_kernels)");
    println!("cargo:rerun-if-changed=kernels/lk_cuda.cu");
    println!("cargo:rerun-if-changed=kernels/lk_cuda.h");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=LK_CUDA_DISABLE");
    if env::var("LK_CUDA_DISABLE").is_ok() {
        eprintln!("backend-cuda: kernels disabled by LK_CUDA_DISABLE");
        return;
    }
    let Some(cuda) = find_cuda() else {
        eprintln!("backend-cuda: no CUDA toolchain found, building runtime stubs");
        return;
    };
    let nvcc = cuda.join("bin/nvcc");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out.join("lk_cuda.o");
    let lib = out.join("liblk_cuda.a");
    let arches =
        env::var("LK_CUDA_ARCHES").unwrap_or_else(|_| "compute_120a,code=sm_120a".to_string());
    let mut cmd = Command::new(&nvcc);
    cmd.arg("-O3")
        .arg("-std=c++17")
        .arg("--threads")
        .arg("0")
        .arg("--compiler-options")
        .arg("-fPIC")
        .arg("-c")
        .arg("kernels/lk_cuda.cu")
        .arg("-o")
        .arg(&obj);
    for a in arches.split(';') {
        cmd.arg("-gencode").arg(format!("arch={a}"));
    }
    let status = cmd.status().expect("run nvcc");
    if !status.success() {
        eprintln!("backend-cuda: nvcc failed, building runtime stubs");
        return;
    }
    let ar = Command::new("ar").arg("rcs").arg(&lib).arg(&obj).status();
    if !ar.map(|s| s.success()).unwrap_or(false) {
        eprintln!("backend-cuda: ar failed, building runtime stubs");
        return;
    }
    println!("cargo:rustc-cfg=cuda_kernels");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=lk_cuda");
    println!("cargo:rustc-link-search=native={}/lib64", cuda.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
