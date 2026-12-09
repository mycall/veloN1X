//! Native top-10 decode routing on the stored BF16 router's logits.

use super::*;
use cudarc::driver::sys;
use crate::gpu::CudaGraph;

const EXPERTS: usize = 512;
const TOPK: usize = 10;
const GUARD: u32 = 0xdead_beef;

// Guard and align every output, including the last-arrival counter.
struct Layout {
    words: Vec<u32>,
    starts: [usize; 7],
}

impl Layout {
    fn new(rows: usize) -> Self {
        let picks = rows * TOPK;
        let mut total = 4;
        let starts = [picks, picks, EXPERTS, picks, 1, picks, 1].map(|len| {
            let start = total;
            total = (start + len + 4) & !3;
            start
        });
        let mut words = vec![GUARD; total];
        words[starts[6]] = 0;
        Self { words, starts }
    }

    fn pointers(&self, output: &CudaSlice<u32>) -> [u64; 7] {
        self.starts.map(|i| *output.device_ptr() + (i * 4) as u64)
    }

    fn compare(&self, expected: &mut [u32], actual: &[u32], rows: usize, case: &str) -> Result<()> {
        let [ids, _, slotmap, idxmap, esel, masks, counter] = self.starts;
        let mut slots = [u32::MAX; EXPERTS];
        let mut count = 0;
        for pick in 0..rows * TOPK {
            let expert = expected[ids + pick] as usize;
            anyhow::ensure!(expert < EXPERTS, "reference expert {expert} out of range");
            if slots[expert] == u32::MAX {
                slots[expert] = count as u32;
                anyhow::ensure!(expected[idxmap + count] == expert as u32, "reference first-seen order");
                expected[masks + count] = 0;
                count += 1;
            }
            expected[masks + slots[expert] as usize] |= 1 << (pick / TOPK);
        }
        anyhow::ensure!(expected[esel] == count as u32 && expected[slotmap..slotmap + EXPERTS] == slots,
                        "reference slot map/count disagree with first-seen construction");
        let mut end = 0;
        for (start, live) in self.starts.into_iter().zip([rows * TOPK, rows * TOPK, EXPERTS, count, 1, count, 1]) {
            anyhow::ensure!(actual[end..start].iter().all(|&v| v == GUARD), "router guard overwritten for {case} M={rows}");
            end = start + live;
        }
        anyhow::ensure!(actual[end..].iter().all(|&v| v == GUARD), "router trailing guard overwritten for {case} M={rows}");
        anyhow::ensure!(actual[counter] == 0, "router counter not rearmed for {case} M={rows}");
        if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
            anyhow::bail!("decode router {case}, M={rows}, word {i}, output starts {:?}: got {:#x}, expected {:#x}",
                          self.starts, actual[i], expected[i]);
        }
        Ok(())
    }
}

fn capture(stream: sys::CUstream, repeats: usize, launch: &impl Fn() -> Result<()>) -> Result<CudaGraph> {
    use std::ptr::null_mut;
    use sys::CUresult::CUDA_SUCCESS;
    // End capture even after a launch error, and free any partially recorded graph.
    unsafe {
        let begin = sys::cuStreamBeginCapture_v2(stream, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
        anyhow::ensure!(begin == CUDA_SUCCESS, "decode router begin capture: {begin:?}");
        let launches = (0..repeats).try_for_each(|_| launch());
        let mut graph = null_mut();
        let end = sys::cuStreamEndCapture(stream, &mut graph);
        if launches.is_err() || end != CUDA_SUCCESS {
            if !graph.is_null() { sys::cuGraphDestroy(graph); }
            launches?;
            anyhow::bail!("decode router end capture: {end:?}");
        }
        let mut exec = null_mut();
        let status = sys::cuGraphInstantiate_v2(&mut exec, graph, null_mut(), null_mut(), 0);
        sys::cuGraphDestroy(graph);
        anyhow::ensure!(status == CUDA_SUCCESS, "decode router graph instantiate: {status:?}");
        Ok(CudaGraph::from_exec(exec, stream))
    }
}

fn timings(l: &Launcher, rows: usize, reference: &impl Fn() -> Result<()>, fused: &impl Fn() -> Result<()>) -> Result<()> {
    // Batch operations inside each graph to amortize WDDM submission time.
    const OPS: usize = 32;
    const REPLAYS: usize = 4;
    let stream = l.stream.stream;
    let graphs = [capture(stream, OPS, reference)?, capture(stream, OPS, fused)?];
    for graph in &graphs { graph.launch(); }
    l.dev.synchronize()?;
    let mut times = [Vec::new(), Vec::new()];
    let mut wins = 0;
    for pair in 0..10 {
        for arm in [pair % 2, 1 - pair % 2] {
            let mut timer = crate::dflash2::round::EvTimer::new();
            timer.mark(stream);
            for _ in 0..REPLAYS { graphs[arm].launch(); }
            timer.mark(stream);
            times[arm].push(timer.elapsed_ms(0) * 1000. / (OPS * REPLAYS) as f32);
        }
        wins += usize::from(times[1][pair] < times[0][pair]);
    }
    let medians = times.map(|mut samples| {
        samples.sort_unstable_by(f32::total_cmp);
        (samples[4] + samples[5]) / 2.
    });
    crate::rprintln!("N1X_DECODE_ROUTER_TIME rows={rows} reference_us={:.3} fused_us={:.3} fused_wins={wins}/10",
                     medians[0], medians[1]);
    Ok(())
}

pub(super) fn check(dev: &Arc<CudaDevice>, l: &Launcher, real: &[f32]) -> Result<()> {
    anyhow::ensure!(real.len() == 16 * EXPERTS, "decode router probe requires 16 stored-weight logit rows");
    for rows in 1..=16 {
        let layout = Layout::new(rows);
        let mut old = dev.htod_sync_copy(&layout.words)?;
        let mut new = dev.htod_sync_copy(&layout.words)?;
        let real = &real[..rows * EXPERTS];
        let mut input = dev.htod_sync_copy(real)?;
        let logits = *input.device_ptr();
        let [ids, wts, slots, idx, count, _, _] = layout.pointers(&old);
        let offsets = dev.alloc_zeros::<u64>(2 * rows * TOPK)?;
        let og = *offsets.device_ptr();
        let od = og + (rows * TOPK * 8) as u64;
        let reference = || -> Result<()> {
            router_topk(l, ids, wts, logits, EXPERTS, TOPK, rows)?;
            xqlaunch!(l, "xq_moe_route", (1, 1, 1), (256, 1, 1), 0,
                      (ids, rows as i32, TOPK as i32, EXPERTS as i32, slots, idx, count, og, od, 137u64, 53u64))
        };
        let [ids, wts, slots, idx, count, masks, counter] = layout.pointers(&new);
        let fused = || -> Result<()> {
            xflaunch!(l, "xf_router_topk_route", (rows as u32, 1, 1), (256, 1, 1), 5120,
                      (ids, wts, logits, slots, idx, count, masks, counter, rows as i32))
        };
        let old_graph = capture(l.stream.stream, 1, &reference)?;
        let new_graph = capture(l.stream.stream, 1, &fused)?;
        for case in ["disjoint", "shared_ties", "nonfinite", "near_ties", "stored_bf16"] {
            let values: Vec<f32> = (0..real.len()).map(|i| {
                let (row, e) = (i / EXPERTS, i % EXPERTS);
                match case {
                    "disjoint" => if e / TOPK == row { 50. - (e % TOPK) as f32 } else { -50. },
                    "shared_ties" => if e % 32 == 1 { 0. } else { -0. },
                    "nonfinite" => match row % 5 {
                        0 => f32::NAN, 2 => f32::NEG_INFINITY,
                        3 if e == 5 => f32::INFINITY, 4 if e == 400 => f32::NAN, _ => real[i],
                    },
                    "near_ties" => f32::from_bits(1f32.to_bits() + ((row + e * 31) % 8) as u32),
                    _ => real[i],
                }
            }).collect();
            dev.htod_sync_copy_into(&values, &mut input)?;
            // Compare eager dispatch first, then another launch through the same captured
            // graphs. Poison even the selected outputs before replay to catch a no-op graph;
            // the last-arrival counter must reset itself between launches.
            for graph in [false, true] {
                let counter = layout.starts[6];
                dev.htod_sync_copy_into(&layout.words[..counter], &mut old.slice_mut(..counter))?;
                dev.htod_sync_copy_into(&layout.words[..counter], &mut new.slice_mut(..counter))?;
                if graph { old_graph.launch(); new_graph.launch(); } else { reference()?; fused()?; }
                dev.synchronize()?;
                let mut expected = dev.dtoh_sync_copy(&old)?;
                layout.compare(&mut expected, &dev.dtoh_sync_copy(&new)?, rows, case)?;
            }
        }
        // The final input came from the actual pack's layer-0 router.
        if matches!(rows, 1 | 2 | 4 | 8 | 16) { timings(l, rows, &reference, &fused)?; }
    }
    crate::rprintln!("N1X_DECODE_ROUTER OK: 160 eager/graph comparisons at M=1..16, exact FP32 weights, IDs, first-seen slots, row masks, guards and rearmed counters");
    Ok(())
}
