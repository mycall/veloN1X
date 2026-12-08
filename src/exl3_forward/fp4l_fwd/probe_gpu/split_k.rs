//! Exercise the N=48 split-K finalizer and nearby fallback shapes with guarded outputs.

use super::*;

pub(super) fn check(dev: &Arc<CudaDevice>, l: &Launcher, fp: &Fp4lPack) -> Result<()> {
    let gdn = fp.mxfp8_rows("model.language_model.layers.0.linear_attn.in_proj_a", 0, 48)?;
    let wide = fp.mxfp8_rows("model.language_model.layers.0.linear_attn.in_proj_qkv", 0, 129)?;
    let k = gdn.k;
    anyhow::ensure!(k == wide.k, "split-K probe GDN inputs have different widths");
    let mut seed = 0xd9_48_2026;
    let x = dev.htod_sync_copy(&lcg_f16(&mut seed, 16 * k, 1.0))?;
    for n in [47usize, 48, 49, 127, 128, 129] {
        let mat = if n == 48 { &gdn } else { &wide };
        let fx = mx8_dev(dev, &mat.codes[..n * k], &mat.scales[..n * (k / 32)], n, k)?;
        let q = fx_quad_wrap(dev, fx, k, n, false)?;
        let fx = q.fx.as_deref().unwrap();
        let FxW::Mx8 { w, s } = fx else { unreachable!() };
        let ks = q.ks;
        anyhow::ensure!(ks > 1, "split-K probe needs multiple slabs");
        let ws = dev.alloc_zeros::<f32>(16 * n * ks as usize)?;
        let reference_ws = dev.alloc_zeros::<f32>(ws.len())?;
        let reference_cnt = dev.alloc_zeros::<u32>(n.div_ceil(128))?;
        for m in 1..=16usize {
            // Keep FP16x2 writes aligned and a canary on both sides.
            let sentinel = 0x7e01u16;
            let initial = vec![sentinel; 2 + m * n + 2];
            let expected = dev.htod_sync_copy(&initial)?;
            let actual = dev.htod_sync_copy(&initial)?;
            let yp = *expected.device_ptr() + 4;
            // The former full-tile reduction is still present in the base kernel.
            let threads = 32 * n.div_ceil(16).min(8) as u32;
            xflaunch!(l, "xf_mx8_gemm", (n.div_ceil(128) as u32, ks, 1), (threads, 1, 1), 0,
                      (w, s, &x, yp, 0u64, &reference_ws, &reference_cnt, m as i32, k as i32, n as i32, ks as i32))?;
            fx_small(l, &q, fx, *x.device_ptr(), *actual.device_ptr() + 4, 0, &ws, m)?;
            dev.synchronize()?;
            let reference = dev.dtoh_sync_copy(&expected)?;
            let got = dev.dtoh_sync_copy(&actual)?;
            anyhow::ensure!(got == reference && got[..2] == [sentinel; 2] && got[2 + m * n..] == [sentinel; 2]
                            && !got[2..2 + m * n].contains(&sentinel),
                            "MXFP8 split-K output or guard mismatch for m={m}, N={n}");
        }
        anyhow::ensure!(dev.dtoh_sync_copy(&q.cnt)?.iter().all(|&v| v == 0), "MXFP8 counter not rearmed, N={n}");
    }
    crate::rprintln!("FP4L_GPU_SPLIT_K OK: 96 MXFP8 shapes matched the full-tile reduction bit for bit");
    // These production launch shapes are whole multiples of a warp, with zero dynamic shared memory.
    use cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR;
    let max_threads = dev.attribute(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)?;
    anyhow::ensure!(max_threads > 0, "invalid CUDA resident thread limit {max_threads}");
    for (name, threads) in [("xf_mx8_fixup48", 96), ("xf_nv4_gu_silu", 128), ("xf_nv4_gu_silu_tc", 256),
                            ("xf_nv4_decode_gu_silu", 128), ("xf_nv4_tc", 256)] {
        let func = dev.get_func(XF_MODULE, name).with_context(|| format!("missing {XF_MODULE} kernel {name}"))?;
        let blocks = func.occupancy_max_active_blocks_per_multiprocessor(threads, 0, None)
            .with_context(|| format!("CUDA occupancy query for {name}"))?;
        let occupancy = 100.0 * f64::from(blocks * threads) / f64::from(max_threads);
        crate::rprintln!("FP4L_GPU_OCCUPANCY kernel={name} threads_per_block={threads} max_blocks_per_sm={blocks} theoretical_occupancy={occupancy:.1}%");
    }
    Ok(())
}
