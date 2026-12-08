//! Compare FP4L prefill routing to the previous GPU kernels and to stable host grouping.

use super::*;

const SENTINEL: i32 = -1234567;

fn check_case(dev: &Arc<CudaDevice>, l: &Launcher, case: &str, ids: &[i32], ne: usize, topk: usize, tile_rows: usize) -> Result<()> {
    let r = ids.len();
    let lengths = [ne, ne + 1, 2 * (ne + r / 16), 1, r, r, r];
    let names = ["counts", "offsets", "tiles", "tile count", "token rows", "expert rows", "candidate map"];
    let mut size = 0;
    let starts = lengths.map(|len| {
        size = (size + 3) & !3; // Keep each device argument 16-byte aligned.
        let start = size;
        size += len + 1; // Leave a guard after each output, including the scalar tile count.
        start
    });
    let [count, offsets, tiles, ntiles, tok, expert, cand] = starts;
    let mut expected = vec![SENTINEL; size];
    let (mut dst, mut tile) = (0usize, 0usize);
    for e in 0..ne {
        let begin = dst;
        expected[offsets + e] = begin as i32;
        for (pick, &id) in ids.iter().enumerate() {
            if id != e as i32 { continue; }
            expected[tok + dst] = (pick / topk) as i32;
            expected[expert + dst] = id;
            expected[cand + pick] = dst as i32;
            dst += 1;
        }
        let n = dst - begin;
        expected[count + e] = n as i32;
        for index in 0..n.div_ceil(tile_rows) {
            expected[tiles + 2 * tile] = e as i32;
            expected[tiles + 2 * tile + 1] = index as i32;
            tile += 1;
        }
    }
    expected[offsets + ne] = dst as i32;
    expected[ntiles] = tile as i32;

    let device_ids = dev.htod_sync_copy(ids)?;
    let input = *device_ids.device_ptr() as u64;
    let scratch_words = r.div_ceil(256) * ne;
    let scratch = dev.htod_sync_copy(&vec![SENTINEL; scratch_words + 1])?;
    let scratch_ptr = *scratch.device_ptr() as u64;
    for stable in [false, true] {
        let output = dev.htod_sync_copy(&vec![SENTINEL; size])?;
        let base = *output.device_ptr() as u64;
        let [cnt, off, tl, nt, rt, re, map] = starts.map(|i| base + (i * size_of::<i32>()) as u64);
        if stable {
            stable_route(l, input, cnt, off, tl, nt, rt, re, map, scratch_ptr, r, ne, topk, tile_rows)?;
        } else {
            xqlaunch!(l, "xq_moe_pf_count", (1, 1, 1), (1024, 1, 1), 0,
                      (input, r as i32, ne as i32, cnt, off, tl, nt, tile_rows as i32))?;
            xqlaunch!(l, "xq_moe_pf_place", (ne as u32, 1, 1), (256, 1, 1), 0,
                      (input, r as i32, topk as i32, off, rt, re, map))?;
        }
        dev.synchronize()?;
        let got = dev.dtoh_sync_copy(&output)?;
        let path = if stable { "stable" } else { "previous" };
        for (field, &start) in starts.iter().enumerate() {
            for index in 0..=lengths[field] {
                let i = start + index;
                anyhow::ensure!(got[i] == expected[i], "GPU route {case} {path} {}[{index}]: got {}, expected {}",
                                names[field], got[i], expected[i]);
            }
        }
    }
    anyhow::ensure!(dev.dtoh_sync_copy(&scratch)?[scratch_words] == SENTINEL, "GPU route {case}: workspace overrun");
    Ok(())
}

pub(super) fn check(dev: &Arc<CudaDevice>, l: &Launcher) -> Result<()> {
    let boundary = |n: usize| (0..n).map(|i| if i % 5 == 0 { 6 } else { 0 }).collect::<Vec<_>>();
    for r in [1, 31, 32, 33, 255, 256, 257, 511, 512, 513] {
        check_case(dev, l, &format!("boundary-{r}"), &boundary(r), 7, 1, 16)?;
    }
    check_case(dev, l, "all-local-to-one-expert", &[0; 1280], 1, 10, 128)?;
    check_case(dev, l, "no-local-experts-selected", &[-1; 270], 512, 10, 64)?;
    let sparse: Vec<i32> = (0..770).map(|i| [-1, 0, 2, 4, 10, 11, 64][i % 7]).collect();
    check_case(dev, l, "filtered", &sparse, 11, 10, 32)?;
    let mixed: Vec<i32> = (0..10240).map(|i| ((i * 17 + i / 10 * 31) % 512) as i32).collect();
    check_case(dev, l, "full-chunk", &mixed, 512, 10, 64)?;
    // Cross 256 histogram blocks with a partially filled final block.
    check_case(dev, l, "long-chunk", &boundary(65540), 7, 10, 128)?;
    crate::rprintln!("FP4L_GPU_ROUTING OK: previous and stable GPU routing match host grouping in all 15 cases");
    Ok(())
}
