//! Check packed row offsets, shape recording and output scaling on the device.
use super::*;

pub(super) fn check(dev: &Arc<CudaDevice>, l: &Launcher) -> Result<()> {
    use std::sync::atomic::Ordering;
    let (k, n, rows) = (128, 64, 64);
    let workspace_bytes = 32 << 20;
    let workspace = dev.alloc_zeros::<u8>(workspace_bytes)?;
    let weights = dev.htod_sync_copy(&vec![half::f16::from_f32(0.5).to_bits(); k * n])?;
    let mut input = vec![0u16; rows * k];
    for (row, values) in input.chunks_exact_mut(k).enumerate() {
        values[0] = half::f16::from_f32((row + 1) as f32).to_bits();
    }
    let input = dev.htod_sync_copy(&input)?;
    for scaled in [true, false] {
        let output = dev.alloc_zeros::<u16>(rows * n)?;
        let (a, b, c, ws) = (*weights.device_ptr(), *input.device_ptr(), *output.device_ptr(), *workspace.device_ptr());
        // Each token contributes four rows. A second split of 16 or 48 would
        // select different plans from those used for the two prompts alone.
        let old_segments = LT_SEGS.with(|v| v.replace(vec![4, 12]));
        let old_record = std::mem::take(&mut *LT_REC.lock().unwrap());
        let was_recording = LT_REC_ON.swap(true, Ordering::Relaxed);
        let result = if scaled {
            exl3_lt_matmul_alpha(l, a, b, c, k, n, rows, true, ws, workspace_bytes, 2.0)
        } else {
            exl3_lt_matmul(l, a, b, c, k, n, rows, true, ws, workspace_bytes)
        };
        LT_REC_ON.store(was_recording, Ordering::Relaxed);
        LT_SEGS.with(|v| v.replace(old_segments));
        let recorded = std::mem::replace(&mut *LT_REC.lock().unwrap(), old_record);
        result?;
        anyhow::ensure!(recorded == [(k, n, 16, true, workspace_bytes), (k, n, 48, true, workspace_bytes)],
            "packed cuBLASLt shapes (scaled={scaled}): {recorded:?}");
        dev.synchronize()?;
        let values = dev.dtoh_sync_copy(&output)?;
        for (row, values) in values.chunks_exact(n).enumerate() {
            let expected = half::f16::from_f32((row + 1) as f32 * if scaled { 1.0 } else { 0.5 }).to_bits();
            anyhow::ensure!(values.iter().all(|&value| value == expected), "packed cuBLASLt row {row} (scaled={scaled})");
        }
    }
    println!("FP4L_GPU_LT_PACKED OK scaled and unit-alpha GEMMs recorded 16 and 48 rows and matched all FP16 outputs");
    Ok(())
}
