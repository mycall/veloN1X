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

#[cfg(test)]
mod tests {
    use super::*;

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
