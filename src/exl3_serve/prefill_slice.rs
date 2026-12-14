//! Feedback for a single joining prompt. Adjust one step at a time so an
//! isolated slow chunk cannot collapse the whole prefill to tiny launches.
pub(super) fn next_width(width: usize, cap: usize, target_ms: u64, elapsed_ms: u64, decoding: bool) -> usize {
    if !decoding {
        return cap;
    }
    if elapsed_ms > target_ms {
        return (width / 2).max(128).min(cap);
    }
    if elapsed_ms < target_ms / 2 {
        return width.saturating_mul(2).min(cap);
    }
    width
}

/// Give the queue an earlier poll during long, wide prefills. Split only
/// the first sweep so later boundaries (including a folded tail) stay put.
pub(super) fn balance_opening(grid: &mut Vec<usize>, cap: usize) {
    if cap >= 2048 && grid.len() >= 3 && grid[0] == cap {
        grid.insert(0, cap / 2 / 128 * 128);
    }
}

/// Wide chunks offer fewer admission points. Bound the number of separate
/// prompt sweeps even when the token budget would fit many tiny requests.
pub(super) fn short_slots(chunk: usize, free: usize) -> usize {
    free.min(if chunk >= 2048 { 2 } else { 1 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_admissions_fit_free_lanes_and_chunk_width() {
        for chunk in [512, 1024, 2047, 2048, 4096] {
            assert_eq!(short_slots(chunk, 0), 0);
            assert_eq!(short_slots(chunk, 1), 1);
        }
        assert_eq!(short_slots(1024, 7), 1);
        assert_eq!(short_slots(2048, 7), 2);
    }

    #[test]
    fn early_poll_preserves_folded_tail() {
        let mut grid = vec![2048, 4096, 6184];
        balance_opening(&mut grid, 2048);
        assert_eq!(grid, [1024, 2048, 4096, 6184]);
    }

    #[test]
    fn opening_preserves_coverage_and_later_boundaries() {
        for cap in [512, 1024, 2048, 2049, 3072, 8192] {
            for n in 1..=4 * cap {
                let mut grid: Vec<_> = (cap..n).step_by(cap).chain([n]).collect();
                let original = grid.clone();
                balance_opening(&mut grid, cap);
                if cap < 2048 || n <= 2 * cap {
                    assert_eq!(grid, original);
                } else {
                    assert_eq!(grid[0] % 128, 0);
                    assert_eq!(&grid[1..], original);
                }
                assert_eq!(grid.last(), Some(&n));
                let mut pos = 0;
                for end in grid {
                    assert!(pos < end && end - pos <= cap);
                    pos = end;
                }
            }
        }
    }

    #[test]
    fn slow_then_fast_and_idle() {
        assert_eq!(next_width(512, 1024, 500, 600, true), 256);
        assert_eq!(next_width(256, 1024, 500, 300, true), 256);
        assert_eq!(next_width(256, 1024, 500, 200, true), 512);
        assert_eq!(next_width(128, 1024, 500, 700, false), 1024);
    }

    #[test]
    fn respects_even_small_caps_and_limits_slowdown() {
        for cap in [1, 64, 128, 255, 512, 1024] {
            let mut width = cap;
            for _ in 0..12 {
                width = next_width(width, cap, 500, 900, true);
                assert!(width > 0 && width <= cap);
            }
            assert_eq!(width, cap.min(128));
            for _ in 0..12 {
                width = next_width(width, cap, 500, 1, true);
            }
            assert_eq!(width, cap);
        }
    }
}
