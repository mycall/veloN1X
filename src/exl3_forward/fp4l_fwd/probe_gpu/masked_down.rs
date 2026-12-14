//! Check every selected expert/down row against the ordinary FP4L serving kernels.

use super::*;

pub(super) fn check(dev: &Arc<CudaDevice>, l: &Launcher, fx: &FxMoe) -> Result<()> {
    const H: usize = 2560;
    const MI: usize = 640;
    const TOPK: usize = 10;
    const GUARD: u16 = 0x7dff;
    const MASK_GUARD: u32 = 0xfefdfcfb;
    const PAD: usize = 8;
    let mut seed = 0xb475_55;
    let x = dev.htod_sync_copy(&lcg_f16(&mut seed, 16 * H, 1.))?;
    let (mut selected_values, mut skipped_values) = (0usize, 0usize);
    for m in 1..=16usize {
        // Each row shares the first 10, 4, or zero experts with the other rows.
        for shared in [TOPK, 4, 0] {
            if m == 1 && shared != TOPK { continue; }
            let active = shared + (TOPK - shared) * m;
            let expert = |s: usize| ((s * 173 + 511) % 512) as i32;
            let ids: Vec<i32> = (0..m * TOPK).map(|i| {
                let row = i / TOPK;
                let j = (i % TOPK + row) % TOPK;
                expert(if j < shared { j } else { row * (TOPK - shared) + j })
            }).collect();
            // Reverse the slot order so an expert ID, top-k index and storage slot all differ.
            let mut idx: Vec<i32> = (0..active).rev().map(expert).collect();
            let expected_masks: Vec<u32> = idx.iter().map(|e| ids.chunks_exact(TOPK).enumerate()
                .fold(0, |mask, (row, picks)| mask | ((picks.contains(e) as u32) << row))).collect();
            idx.push(-1); // an extra grid slot must never read this padded expert
            let slots = idx.len();
            let (ids, idx) = (dev.htod_sync_copy(&ids)?, dev.htod_sync_copy(&idx)?);
            let esel = dev.htod_sync_copy(&[active as i32])?;
            let masks = dev.htod_sync_copy(&vec![MASK_GUARD; slots + 2])?;
            let mut din_ref = dev.alloc_zeros::<u16>(active * m * MI)?;
            let din = dev.htod_sync_copy(&vec![GUARD; PAD + slots * m * MI + PAD])?;
            let mut yd_ref = dev.alloc_zeros::<u16>(active * m * H)?;
            let yd = dev.htod_sync_copy(&vec![GUARD; PAD + slots * m * H + PAD])?;
            let din_p = *din.device_ptr() + (2 * PAD) as u64;
            let yd_p = *yd.device_ptr() + (2 * PAD) as u64;
            let mask_p = *masks.device_ptr() + 4;
            let (gu_grid, down_grid) = (((MI / 32) as u32, slots as u32, 1), ((H / 64) as u32, slots as u32, 1));
            xflaunch!(l, "xf_nv4_decode_gu_silu", gu_grid, (128, 1, 1), 0,
                      (&fx.gu_w, &fx.gu_s, &fx.gs, &x, &mut din_ref, &idx, &esel, m as i32, H as i32, MI as i32))?;
            xflaunch!(l, "xf_nv4_moe", down_grid, (128, 1, 1), 0,
                      (&fx.dn_w, &fx.dn_s, &fx.gs, &din_ref, (m * MI) as i64, &mut yd_ref, &idx, &esel,
                       m as i32, MI as i32, H as i32, H as i32))?;
            xflaunch!(l, "xf_nv4_decode_gu_mask", gu_grid, (128, 1, 1), 0,
                      (&fx.gu_w, &fx.gu_s, &fx.gs, &x, din_p, &idx, &esel, m as i32, H as i32, MI as i32, &ids, mask_p))?;
            xflaunch!(l, "xf_nv4_down_mask", down_grid, (128, 1, 1), 0,
                      (&fx.dn_w, &fx.dn_s, &fx.gs, din_p, yd_p, &idx, &esel, mask_p, m as i32, MI as i32, H as i32))?;
            dev.synchronize()?;
            if m == 1 {
                let single = dev.htod_sync_copy(&vec![GUARD; PAD + slots * H + PAD])?;
                let single_p = *single.device_ptr() + (2 * PAD) as u64;
                xflaunch!(l, "xf_nv4_down_single", down_grid, (128, 1, 1), 0,
                          (&fx.dn_w, &fx.dn_s, &fx.gs, &din_ref, single_p, &idx, &esel))?;
                let got = dev.dtoh_sync_copy(&single)?;
                let end = PAD + active * H;
                anyhow::ensure!(got[PAD..end] == dev.dtoh_sync_copy(&yd_ref)? &&
                                got[..PAD].iter().chain(&got[end..]).all(|&v| v == GUARD),
                                "single-row down projection or guards differ");
            }
            let mask_host = dev.dtoh_sync_copy(&masks)?;
            anyhow::ensure!(mask_host[1..1 + active] == expected_masks && mask_host[0] == MASK_GUARD
                            && mask_host[1 + active..].iter().all(|&v| v == MASK_GUARD),
                            "expert mask bits or guards differ, m={m} shared={shared}");
            for (actual, reference, dim) in [(&din, &din_ref, MI), (&yd, &yd_ref, H)] {
                let got = dev.dtoh_sync_copy(actual)?;
                let expected = dev.dtoh_sync_copy(reference)?;
                let end = PAD + active * m * dim;
                anyhow::ensure!(got[..PAD].iter().chain(&got[end..]).all(|&v| v == GUARD),
                                "expert output guard overwritten, m={m} shared={shared} dim={dim}");
                for (i, row) in got[PAD..end].chunks_exact(dim).enumerate() {
                    if dim == H && expected_masks[i / m] & (1 << (i % m)) == 0 {
                        anyhow::ensure!(row.iter().all(|&v| v == GUARD), "unselected down row overwritten at slot-row {i}, m={m}");
                        skipped_values += dim;
                    } else {
                        anyhow::ensure!(row == &expected[i * dim..(i + 1) * dim],
                                        "expert output differs at slot-row {i}, m={m} shared={shared} dim={dim}");
                        if dim == H { selected_values += dim; }
                    }
                }
            }
        }
    }
    crate::rprintln!("FP4L_GPU_MASKED_DOWN OK: {selected_values} selected FP16 down values matched; {skipped_values} unselected values and guards intact, widths 1-16");
    Ok(())
}
