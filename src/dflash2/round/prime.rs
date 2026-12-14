//! Live columns of a DFlash2 prompt window, in capture-buffer coordinates.

pub(crate) fn live_columns(rows: usize, depth: usize) -> std::ops::Range<usize> {
    rows.saturating_sub(depth)..rows
}

/// Number of trailing rows to capture and inject. A decode between chunks
/// can see the current window, otherwise only the final window is visible.
pub(crate) fn capture_rows(rows: usize, remaining: usize, depth: usize, interleaved: bool) -> usize {
    let overwritten = if interleaved { 0 } else { remaining };
    rows.min(depth.saturating_sub(overwritten))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prime_matches_serial_ring_without_duplicate_writers() {
        let depth = 2048;
        for start in [0, 13, 4095] {
            for width in [128, 2047, 2048, 2049, 3072, 4096, 8192] {
                for rows in [1, 2047, 2048, 2049, 4096, 8193, 131070] {
                    let mut serial = vec![None; depth];
                    let mut actual = serial.clone();
                    let mut eager = serial.clone();
                    let mut captured = 0;
                    for pos in (start..start + rows).step_by(width) {
                        let end = (pos + width).min(start + rows);
                        for p in pos..end {
                            serial[p % depth] = Some(p);
                        }
                        let remaining = start + rows - end;
                        let cols = live_columns(end - pos, depth);
                        assert!(cols.len() <= depth);
                        assert_eq!(cols.len(), capture_rows(end - pos, remaining, depth, true));
                        for col in cols {
                            eager[(pos + col) % depth] = Some(pos + col);
                        }
                        assert_eq!(eager, serial);
                        let count = capture_rows(end - pos, remaining, depth, false);
                        captured += count;
                        for p in end - count..end {
                            actual[p % depth] = Some(p);
                        }
                    }
                    assert_eq!(captured, rows.min(depth));
                    assert_eq!(actual, serial, "start={start} width={width} rows={rows}");
                }
            }
        }
    }
}
