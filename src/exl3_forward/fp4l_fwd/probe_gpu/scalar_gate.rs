//! Direct scalar shared gates against the serving channel kernels on native N1X.

use super::*;

pub(super) fn check(dev: &Arc<CudaDevice>, l: &Launcher, fp: &Fp4lPack) -> Result<()> {
    const H: usize = 2560;
    const K: usize = 10;
    const GUARD: u16 = 0x7bff;
    let bytes = fp.raw("model.language_model.layers.0.mlp.shared_expert_gate.weight")?;
    anyhow::ensure!(bytes.len() == H * 2, "unexpected FP4L shared gate size");
    let stored: Vec<u16> = bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    let sgc = dev.htod_sync_copy(&sg_channel_constants(H))?;
    let mut seed = 0x65c1_1a7e_u64;
    let mut total = 0;
    for (m, edges) in [(1, false), (4, false), (16, false), (65, false), (16, true)] {
        let mut x = lcg_f16(&mut seed, m * H, 1.);
        let mut sg = stored.clone();
        if edges {
            sg.fill(0);
            sg[0] = 0x4000; // BF16 2, so maximum finite FP16 input exceeds the channel clamp.
            sg[1] = 0x3000; // 2^-31; times the minimum FP16 subnormal crosses the last channel bit.
            x.fill(0);
            for (row, bits) in [0, 0x8000, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe00,
                                1, 0x8001, 0x3c01, 0xb3ff, 0x4212, 0xcabc].into_iter().enumerate() {
                x[row * H] = bits;
            }
            x[14 * H + 1] = 1;
            x[15 * H + 1] = 0x8001;
        }
        let (sg, x) = (dev.htod_sync_copy(&sg)?, dev.htod_sync_copy(&x)?);
        let channels = dev.htod_sync_copy(&vec![0u16; m * H])?;
        let gate = dev.htod_sync_copy(&vec![-123f32; m + 1])?;
        sg_gate(l, *channels.device_ptr(), &sg, *x.device_ptr(), H, m)?;
        sg_scalar(l, &gate, &sg, &x, H, m)?;

        // The legacy FP32 combine with unit shared inputs and no routed terms exposes the exact sigmoid.
        let mut reference_gate = dev.alloc_zeros::<f32>(m * H)?;
        let ones = dev.htod_sync_copy(&vec![0x3c00u16; m * H])?;
        let absent = dev.htod_sync_copy(&vec![-1i32; m])?;
        let zeros = dev.htod_sync_copy(&vec![0f32; m])?;
        xqlaunch!(l, "xq_moe_combine_rows_ep2_k10", (m as u32, 1, 1), (320, 1, 1), 0,
                  (&mut reference_gate, &ones, &ones, &absent, &zeros, &sgc, &channels, 1i32, H as i32, m as i32, 1i32))?;
        dev.synchronize()?;
        let reference = dev.dtoh_sync_copy(&reference_gate)?;
        let actual = dev.dtoh_sync_copy(&gate)?;
        anyhow::ensure!(actual[m] == -123., "shared gate guard overwritten at m={m}");
        for row in 0..m {
            anyhow::ensure!(actual[row].to_bits() == reference[row * H].to_bits(),
                            "shared gate FP32 mismatch, m={m} row={row} edges={edges}");
        }
        let yd = dev.htod_sync_copy(&lcg_f16(&mut seed, K * m * H, 1.5))?;
        let ysh = dev.htod_sync_copy(&lcg_f16(&mut seed, m * H, 2.))?;
        let wts = dev.htod_sync_copy(&(0..m * K).map(|i| ((i * 13) % 29) as f32 / 29.).collect::<Vec<_>>())?;
        let ids = dev.htod_sync_copy(&(0..m * K).map(|i| ((i * 3) % K) as i32).collect::<Vec<_>>())?;
        let slots = dev.htod_sync_copy(&[3, 7, -1, 5, 0, 2, -1, 9, 1, 8])?;
        let cand = dev.htod_sync_copy(&(0..m * K).rev().map(|i| i as i32).collect::<Vec<_>>())?;
        for compact in [false, true] {
            let mut old = dev.alloc_zeros::<u16>(m * H)?;
            let mut new = dev.htod_sync_copy(&vec![GUARD; m * H + 1])?;
            if compact {
                xqlaunch!(l, "xq_moe_combine_rows", (m as u32, 1, 1), (1024, 1, 1), 4096,
                          (&mut old, &yd, &ysh, &cand, &wts, &sgc, &channels, K as i32, H as i32, m as i32))?;
            } else {
                xqlaunch!(l, "xq_moe_combine", (m as u32, 1, 1), (1024, 1, 1), 4096,
                          (&mut old, &yd, &ysh, &ids, &wts, &slots, &sgc, &channels, K as i32, H as i32, m as i32))?;
            }
            sg_combine(l, &mut new, &yd, &ysh, if compact { &cand } else { &ids }, &wts,
                       if compact { None } else { Some(&slots) }, &gate, K, H, m)?;
            dev.synchronize()?;
            let a = dev.dtoh_sync_copy(&old)?;
            let b = dev.dtoh_sync_copy(&new)?;
            let differences = count_diff(&a, &b[..m * H]);
            anyhow::ensure!(differences == 0 && b[m * H] == GUARD,
                            "scalar shared-gate combine: {differences} differences, m={m} compact={compact} edges={edges}");
            total += a.len();
        }
    }
    println!("N1X_SCALAR_SHARED_GATE OK: {total} FP16 elements, FP32 gate bits and output guards match");
    Ok(())
}
