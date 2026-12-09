//! Native Windows UMA admission for the single-device FP4-Local server.

use anyhow::{ensure, Result};

pub(crate) fn disk_free(path: &std::path::Path) -> std::io::Result<u64> {
    use std::os::windows::ffi::OsStrExt;
    extern "system" {
        fn GetDiskFreeSpaceExW(path: *const u16, free: *mut u64, total: *mut u64, volume_free: *mut u64) -> i32;
    }
    let abs = std::path::absolute(path)?;
    let dir = abs.ancestors().find(|p| p.is_dir()).ok_or(std::io::ErrorKind::NotFound)?;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut bytes = 0;
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut bytes, std::ptr::null_mut(), std::ptr::null_mut()) };
    if ok == 0 { Err(std::io::Error::last_os_error()) } else { Ok(bytes) }
}

pub(crate) fn thread_cpu_ms() -> f64 {
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetThreadTimes(thread: isize, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    }
    let (mut created, mut exited, mut kernel, mut user) = (0, 0, 0, 0);
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) };
    assert_ne!(ok, 0, "GetThreadTimes failed");
    (kernel + user) as f64 / 10_000.0
}

#[repr(C)]
#[derive(Default)]
struct Budget {
    dedicated: u64, shared: u64, local_budget: u64, local_usage: u64,
    cuda_free: u64, cuda_total: u64, host_available: u64, commit_available: u64,
    adapter_dedicated_usage: u64, adapter_shared_usage: u64,
}

extern "C" {
    fn velo_n1x_budget(out: *mut Budget) -> i32;
    fn velo_n1x_host_memory(available: *mut u64, commit: *mut u64) -> i32;
}

pub fn host_available() -> Option<u64> {
    let (mut physical, mut commit) = (0, 0);
    (unsafe { velo_n1x_host_memory(&mut physical, &mut commit) } == 0)
        .then_some(physical.min(commit))
}

impl Budget {
    fn read() -> Result<Self> {
        let mut sample = Self::default();
        let rc = unsafe { velo_n1x_budget(&mut sample) };
        ensure!(rc == 0, "could not query native CUDA/DXGI/host budgets (stage {rc})");
        Ok(sample)
    }

    fn free_dedicated(&self) -> u64 { self.dedicated.saturating_sub(self.adapter_dedicated_usage) }
    fn free_shared(&self) -> u64 { self.shared.saturating_sub(self.adapter_shared_usage) }
    fn gpu_room(&self) -> u64 {
        self.free_dedicated().saturating_add(self.free_shared())
            .min(self.cuda_free).min(self.local_budget.saturating_sub(self.local_usage))
    }
}

fn gib(bytes: u64) -> f64 { bytes as f64 / (1u64 << 30) as f64 }
fn reserve_bytes() -> u64 { crate::memwatch::watchdog_floor_bytes().max(2 << 30) }

pub fn check_graph_headroom() -> Result<()> {
    let b = Budget::read()?;
    let gpu = b.gpu_room();
    let host = b.host_available.min(b.commit_available);
    let reserve = reserve_bytes();
    eprintln!("[N1X] after graph capture: device headroom {:.2} GiB, host headroom {:.2} GiB, reserve {:.2} GiB",
              gib(gpu), gib(host), gib(reserve));
    ensure!(gpu.min(host) >= reserve, "insufficient FP4-Local headroom after graph capture: device {:.2}, host {:.2}, required reserve {:.2} GiB",
            gib(gpu), gib(host), gib(reserve));
    Ok(())
}

pub fn check_fp4l_fit(dir: &str, parts: crate::exl3_serve::FitParts, lanes: usize, ple: &str) -> Result<()> {
    let b = Budget::read()?;
    let (free_dedicated, free_shared, gpu_room) = (b.free_dedicated(), b.free_shared(), b.gpu_room());
    let host_room = b.host_available.min(b.commit_available);
    let sidecar = crate::fp4l::mtp_sidecar_in_dir(std::path::Path::new(dir))
        .map(std::fs::metadata).transpose()?.map_or(0, |m| m.len());
    let lanes_bytes = parts.lazy_lane_bytes(lanes).unwrap_or(parts.per_lane * lanes as u64);
    let gpu_need = parts.weights + parts.fixed + lanes_bytes + sidecar;
    // Keep allocator/desktop headroom in both budgets; they describe overlapping physical memory.
    let reserve = reserve_bytes();
    // LOCAL.CurrentUsage is process-local. Other processes can occupy the carveout too.
    // In the conservative placement estimate, up to the entire shared region could be
    // included in current free device bytes. Charge the remaining demand to host headroom.
    let dedicated_room = gpu_room.saturating_sub(free_shared).min(free_dedicated);
    let spill = gpu_need.saturating_sub(dedicated_room);
    // Allow for temporary per-layer reads, repacking and the process working set.
    let host_need = (4 << 30) + spill + if ple == "ram" { parts.table } else { 0 };
    eprintln!("[N1X] dedicated {:.2} + shared {:.2} GiB; local budget {:.2}, CUDA free {:.2}; estimated GPU peak {:.2}, host room {:.2} GiB",
        gib(b.dedicated), gib(b.shared), gib(b.local_budget), gib(b.cuda_free), gib(gpu_need), gib(host_room));
    eprintln!("[N1X] adapter-wide remaining: dedicated {:.2}, shared {:.2} GiB", gib(free_dedicated), gib(free_shared));
    ensure!(gpu_need + reserve <= gpu_room,
        "FP4-Local requires {:.2} GiB including reserve; {:.2} GiB available to device allocations", gib(gpu_need+reserve), gib(gpu_room));
    ensure!(host_need + reserve <= host_room,
        "FP4-Local needs {:.2} GiB host headroom including reserve; {:.2} GiB available (PLE mode {ple})",
        gib(host_need+reserve), gib(host_room));
    if ple == "auto" && host_need + parts.table * 2 + reserve > host_room {
        crate::opts::set(crate::opt!("ple-ram"), "ssd");
    }
    Ok(())
}
