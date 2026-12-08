//! Actual Flash-Next indexer weights. Check both FP16 projection and BF16 cache
//! contents across the dense-to-sparse boundary using the full projection as reference.

use super::*;

pub(super) fn check(dev: &Arc<CudaDevice>, l: &Launcher, fp: &Fp4lPack) -> Result<()> {
    let opt = crate::opt!("n1x-dense-key-projection");
    if !crate::opts::is_on_value(crate::opts::get(opt).as_deref().unwrap_or(opt.def().def)) || prefill_dense_lt() {
        crate::rprintln!("FP4L_GPU_INDEX_KEYS SKIP: requires key projection on and exact wide GEMM");
        return Ok(());
    }
    let stem = "model.language_model.layers.3.self_attn.indexer.index_qk_proj";
    let q = fx_quad(dev, fp, stem, None, None, false)?;
    let fx = q.fx.as_deref().unwrap();
    let (k, n, hd, max_rows) = (q.k as usize, q.n as usize, 128usize, 1024usize);
    anyhow::ensure!((k, n) == (2560, 640), "unexpected Flash-Next indexer dimensions");
    let cfg = fp.cfg_json.get("text_config").unwrap_or(&fp.cfg_json);
    let budget = cfg["indexer_budget"].as_u64().context("indexer_budget")? as usize;
    let ratio = cfg["indexer_compress_ratio"].as_u64().context("indexer_compress_ratio")? as usize;
    let first_sparse = budget + ratio;
    anyhow::ensure!(first_sparse >= max_rows, "key probe expects at least {max_rows} dense positions");
    let mut seed = 0x5eaf_2052;
    let x = dev.htod_sync_copy(&lcg_f16(&mut seed, max_rows * k, 1.0))?;
    let ws = dev.alloc_zeros::<f32>(q.ks.max(1) as usize * 16 * n)?;
    // Both wide projections use the exact MXFP8 kernel, which needs no recon staging.
    let rb = ReconBufs { ws: 0, ws_len: 0, rc: 0, ltws: 0, ltws_len: 0 };
    let mut compact = dev.alloc_zeros::<u16>(max_rows * n + 1)?;
    let mut full = dev.alloc_zeros::<u16>(max_rows * n)?;
    let stride = first_sparse + 4;
    let guard = 0x7fc1u16;
    let mut checked = 0usize;
    // End each dense batch at the final dense position. Then project a full
    // two-row straddle, reusing the same output allocation as the compact path.
    for m in [1usize, 2, 4, 8, 16, 17, 128, 1024] {
        let mut expected = vec![guard; 2 * stride * hd];
        let mut cache = dev.htod_sync_copy(&expected)?;
        for dense in [true, false] {
            let rows = if dense { m } else { 2 };
            let start = if dense { first_sparse - rows } else { first_sparse - 1 };
            let positions = dev.htod_sync_copy(&(start as i32..(start + rows) as i32).collect::<Vec<_>>())?;
            let slots = dev.htod_sync_copy(&vec![1i32; rows])?;
            fx_chain(l, &q, fx, &x, &mut full, rows, &ws, Some(&rb))?;
            let pitch = if dense {
                anyhow::ensure!(fx_dense_keys(l, &q, &x, &mut compact, rows, &ws, true, hd)?,
                                "key-only projection was skipped for {rows} rows");
                hd
            } else {
                fx_chain(l, &q, fx, &x, &mut compact, rows, &ws, Some(&rb))?;
                n
            };
            xqlaunch!(l, "xq_qsa_dense_key_append", ((rows * hd).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0,
                      (&mut cache, &compact, &positions, &slots, stride as i32, pitch as i32, hd as i32, rows as i32))?;
            dev.synchronize()?;
            let mut projected = vec![0u16; rows * pitch];
            let mut reference = vec![0u16; rows * n];
            dev.dtoh_sync_copy_into(&compact.slice(..rows * pitch), &mut projected)?;
            dev.dtoh_sync_copy_into(&full.slice(..rows * n), &mut reference)?;
            for (i, (got, all)) in projected.chunks_exact(pitch).zip(reference.chunks_exact(n)).enumerate() {
                anyhow::ensure!(got == &all[n - pitch..], "indexer FP16 mismatch at position {} (m={rows}, pitch={pitch})", start + i);
                let out = (stride + start + i) * hd;
                for (dst, &bits) in expected[out..out + hd].iter_mut().zip(&all[n - hd..]) {
                    *dst = half::bf16::from_f32(half::f16::from_bits(bits).to_f32()).to_bits();
                }
            }
            anyhow::ensure!(dev.dtoh_sync_copy(&cache)? == expected, "BF16 cache or slot guards differ at m={rows}, pitch={pitch}");
            checked += rows * pitch;
        }
    }
    anyhow::ensure!(dev.dtoh_sync_copy(&q.cnt)?.iter().all(|&v| v == 0), "indexer split-K counters were not rearmed");
    crate::rprintln!("FP4L_GPU_INDEX_KEYS OK: {checked} FP16 words, BF16 slot cache and guards match the full MXFP8 indexer through position {first_sparse}, widths 1/2/4/8/16/17/128/1024");
    Ok(())
}
