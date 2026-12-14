//! Optional stream timestamps for one eager prefill. Read after the driver's
//! normal chunk sync, never between stages. Idle stream time is included.
use anyhow::{ensure, Result};
use cudarc::driver::sys;

pub(crate) struct PrefillProfile {
    stream: Option<sys::CUstream>,
    marks: Vec<(&'static str, sys::CUevent)>,
}

impl PrefillProfile {
    pub(super) fn new(model: &super::FwdModel) -> Result<Self> {
        let mut profile = Self::off();
        if crate::opts::var(crate::opt!("exl3-prefill-profile")).is_ok() && !model.stream_capturing() {
            profile.stream = Some(model.stream.stream);
            profile.mark("start")?;
        }
        Ok(profile)
    }

    pub(super) fn off() -> Self {
        Self { stream: None, marks: Vec::new() }
    }

    #[inline]
    pub(super) fn mark(&mut self, stage: &'static str) -> Result<()> {
        let Some(stream) = self.stream else { return Ok(()) };
        let mut event = std::ptr::null_mut();
        let rc = unsafe { sys::cuEventCreate(&mut event, 0) };
        ensure!(rc == sys::CUresult::CUDA_SUCCESS, "prefill event create: {rc:?}");
        self.marks.push((stage, event));
        let rc = unsafe { sys::cuEventRecord(event, stream) };
        ensure!(rc == sys::CUresult::CUDA_SUCCESS, "prefill event record: {rc:?}");
        Ok(())
    }

    pub(super) fn report(&self, pos: usize, rows: usize) -> Result<()> {
        if self.stream.is_none() { return Ok(()) }
        let mut times = std::collections::BTreeMap::new();
        for pair in self.marks.windows(2) {
            let mut ms = 0f32;
            let rc = unsafe { sys::cuEventElapsedTime(&mut ms, pair[0].1, pair[1].1) };
            ensure!(rc == sys::CUresult::CUDA_SUCCESS, "prefill event elapsed: {rc:?}");
            *times.entry(pair[1].0).or_insert(0f64) += ms as f64;
        }
        let total = times.values().sum::<f64>();
        let fields = times.iter().map(|(k, v)| format!("{k}={v:.3}")).collect::<Vec<_>>().join(" ");
        crate::rprintln!("[prefill-ms] pos={pos} rows={rows} total={total:.3} {fields}");
        Ok(())
    }
}

impl Drop for PrefillProfile {
    fn drop(&mut self) {
        for &(_, event) in &self.marks {
            unsafe { sys::cuEventDestroy_v2(event); }
        }
    }
}
