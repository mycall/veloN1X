#[path = "../../src/n1x.rs"]
mod n1x;
mod exl3_serve {
    #[derive(Copy, Clone)]
    pub struct FitParts {
        pub weights: u64,
        pub fixed: u64,
        pub per_lane: u64,
        pub table: u64,
    }
}
mod fp4l {
    pub fn mtp_sidecar_in_dir(_: &std::path::Path) -> Option<std::path::PathBuf> {
        None
    }
}
mod memwatch {
    pub fn watchdog_floor_bytes() -> u64 {
        5 << 30
    }
}
#[macro_export]
macro_rules! opt {
    ($key:literal) => {
        $key
    };
}
mod opts {
    pub fn set(_: &str, _: &str) {}
}
use std::sync::Mutex;
static SAMPLE: Mutex<[u64; 10]> = Mutex::new([0; 10]);
#[no_mangle]
unsafe extern "C" fn velo_n1x_budget(out: *mut [u64; 10]) -> i32 {
    *out = *SAMPLE.lock().unwrap();
    0
}
#[no_mangle]
unsafe extern "C" fn velo_n1x_host_memory(a: *mut u64, c: *mut u64) -> i32 {
    *a = 0;
    *c = 0;
    0
}
fn main() {
    let gib = 1u64 << 30;
    let check = |weights, free, budget, used, host, commit, adapter_used| {
        *SAMPLE.lock().unwrap() = [96, 15, budget, used, free, 110, host, commit, adapter_used, 0].map(|v| v * gib);
        n1x::check_fp4l_fit(
            ".",
            exl3_serve::FitParts {
                weights: weights * gib,
                per_lane: 0,
                fixed: 0,
                table: 0,
            },
            1,
            "ssd",
        )
        .is_ok()
    };
    assert!(check(98, 105, 110, 0, 20, 40, 0));
    assert!(!check(98, 100, 110, 0, 20, 40, 0));
    assert!(!check(98, 105, 105, 4, 20, 40, 0));
    assert!(!check(98, 105, 110, 0, 15, 40, 0));
    assert!(!check(98, 105, 110, 0, 20, 15, 0));
    assert!(check(88, 103, 110, 0, 18, 140, 0));
    assert!(!check(88, 103, 110, 0, 20, 40, 85));
    println!("Passed seven simulated admission cases, including a 98 GiB fit and separate CUDA/DXGI/host/commit/adapter-wide refusals");
}
