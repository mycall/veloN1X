#[path = "../../src/n1x.rs"]
mod n1x;
mod exl3_serve {
    #[derive(Copy, Clone)]
    pub struct FitParts {
        pub weights: u64,
        pub fixed: u64,
        pub per_lane: u64,
        pub table: u64,
        pub lazy_lanes: Option<u64>,
    }
    impl FitParts {
        pub fn lazy_lane_bytes(self, _: usize) -> Option<u64> { self.lazy_lanes }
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
                lazy_lanes: None,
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
    *SAMPLE.lock().unwrap() = [96, 15, 110, 0, 103, 110, 30, 140, 0, 0].map(|v| v * gib);
    let parts = exl3_serve::FitParts {
        weights: 85 * gib, fixed: 3 * gib, per_lane: 5 * gib, table: 0, lazy_lanes: None,
    };
    assert!(n1x::check_fp4l_fit(".", parts, 4, "ssd").is_err());
    assert!(n1x::check_fp4l_fit(".", exl3_serve::FitParts { lazy_lanes: Some(8 * gib), ..parts }, 4, "ssd").is_ok());
    assert!(n1x::check_fp4l_fit(".", exl3_serve::FitParts { lazy_lanes: Some(13 * gib), ..parts }, 4, "ssd").is_err());
    let after_capture = |cuda: u64, local: u64, host: u64, commit: u64| {
        *SAMPLE.lock().unwrap() = [96, 15, 110, 110 - local, cuda, 110, host, commit, 0, 0].map(|v| v * gib);
        n1x::check_graph_headroom().is_ok()
    };
    assert!(after_capture(5, 5, 5, 5));
    assert!(!after_capture(4, 5, 5, 5));
    assert!(!after_capture(5, 4, 5, 5));
    assert!(!after_capture(5, 5, 4, 5));
    assert!(!after_capture(5, 5, 5, 4));
    println!("Passed five post-capture reserve cases");
    println!("Passed ten simulated admission cases, including lazy versus static KV and separate CUDA/DXGI/host/commit/adapter-wide refusals");
}
