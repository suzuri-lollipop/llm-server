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

/// Auto-detect local GPU compute capability via `nvidia-smi`, falling back to
/// a fat binary covering both Ampere (`sm_86`, e.g. RTX 3090) and Blackwell
/// (`sm_120a`, e.g. RTX PRO 4000/6000 Blackwell).
fn detect_cuda_arches() -> String {
    let default_multi = "compute_86,code=sm_86;compute_120a,code=sm_120a".to_string();
    let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    else {
        return default_multi;
    };
    if !out.status.success() {
        return default_multi;
    }
    let mut specs: Vec<String> = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let s = line.trim();
        let Some((maj_s, min_s)) = s.split_once('.') else {
            continue;
        };
        let (Ok(maj), Ok(min)) = (maj_s.parse::<u32>(), min_s.parse::<u32>()) else {
            continue;
        };
        let code = maj * 10 + min;
        // Hopper (90) and Blackwell (100/120) need the `a` suffix for
        // architecture-accelerated PTX instructions (e.g. `cvt.rn.f16x2.e2m1x2`).
        let suffix = if matches!(code, 90 | 100 | 120 | 121) {
            "a"
        } else {
            ""
        };
        let spec = format!("compute_{code}{suffix},code=sm_{code}{suffix}");
        if !specs.contains(&spec) {
            specs.push(spec);
        }
    }
    if specs.is_empty() {
        default_multi
    } else {
        specs.join(";")
    }
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(cuda_kernels)");
    println!("cargo:rerun-if-changed=kernels/lk_cuda.cu");
    println!("cargo:rerun-if-changed=kernels/lk_cuda.h");
    println!("cargo:rerun-if-changed=kernels/lk_iq_grids.cuh");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=LK_CUDA_ARCHES");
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
    let arches = env::var("LK_CUDA_ARCHES").unwrap_or_else(|_| detect_cuda_arches());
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
