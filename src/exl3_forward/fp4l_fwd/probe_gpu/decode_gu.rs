//! Compare the fused decode output against both unfused kernels using the stored expert weights.

use super::*;

pub(super) fn check(dev: &Arc<CudaDevice>, l: &Launcher, fx: &FxMoe) -> Result<()> {
    let (h, mi) = (2560usize, 640usize);
    let mut seed = 0xf048;
    let mut input = lcg_f16(&mut seed, 16 * h, 1.0);
    // Include both signed zeros, tiny inputs and large signed sigmoid arguments.
    for (i, v) in input.iter_mut().enumerate() {
        match (i / h) % 4 {
            1 => *v &= 0x8000,
            2 => *v = (*v & 0x8000) | 1,
            3 => *v = half::f16::from_f32(half::f16::from_bits(*v).to_f32() * 256.0).to_bits(),
            _ => {}
        }
    }
    let x = dev.htod_sync_copy(&input)?;
    let mut compared = 0usize;
    for m in 1..=16usize {
        // All tokens selected the same ten experts, or all expert selections
        // were disjoint. An invalid padded idxmap entry must never be read.
        for selected in [10, m * 10] {
            let slots = selected + 1;
            let mut ids: Vec<i32> = (0..selected).map(|i| ((i * 173 + m) % 512) as i32).collect();
            ids.push(-1);
            let idxmap = dev.htod_sync_copy(&ids)?;
            let esel = dev.htod_sync_copy(&[selected as i32])?;
            let live = selected * m * mi;
            let mut gu = dev.alloc_zeros::<u16>(2 * live)?;
            let mut expected = dev.alloc_zeros::<u16>(live)?;
            xflaunch!(l, "xf_nv4_moe", ((2 * mi / 64) as u32, slots as u32, 1), (128, 1, 1), 0,
                      (&fx.gu_w, &fx.gu_s, &fx.gs, &x, 0i64, &mut gu, &idxmap, &esel,
                       m as i32, h as i32, (2 * mi) as i32, mi as i32))?;
            xqlaunch!(l, "xq_moe_gate_mul", ((slots * m * mi).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                      (&mut expected, &gu, (m * mi) as i64, &esel))?;
            let guard = 0x7dffu16;
            let actual = dev.htod_sync_copy(&vec![guard; slots * m * mi + 4])?;
            xflaunch!(l, "xf_nv4_decode_gu_silu", ((mi / 32) as u32, slots as u32, 1), (128, 1, 1), 0,
                      (&fx.gu_w, &fx.gu_s, &fx.gs, &x, *actual.device_ptr() + 4, &idxmap, &esel,
                       m as i32, h as i32, mi as i32))?;
            dev.synchronize()?;
            let got = dev.dtoh_sync_copy(&actual)?;
            let want = dev.dtoh_sync_copy(&expected)?;
            let mismatches = count_diff(&got[2..2 + live], &want);
            anyhow::ensure!(mismatches == 0 && got[..2].iter().chain(&got[2 + live..]).all(|&v| v == guard),
                            "NVFP4 decode fusion m={m} experts={selected}: {mismatches} bit differences or overwritten padding");
            compared += live;
        }
    }
    crate::rprintln!("FP4L_GPU_DECODE_GU OK: {compared} FP16 values matched at widths 1-16, shared and disjoint expert selections, guards intact");
    Ok(())
}
