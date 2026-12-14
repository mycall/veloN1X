//! Live columns of a DFlash2 prompt window, in capture-buffer coordinates.

pub(crate) fn live_columns(rows: usize, depth: usize) -> std::ops::Range<usize> {
    rows.saturating_sub(depth)..rows
}

pub(crate) fn needs_prime(remaining: usize, depth: usize, interleaved: bool) -> bool {
    interleaved || remaining < depth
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
                    for pos in (start..start + rows).step_by(width) {
                        let end = (pos + width).min(start + rows);
                        for p in pos..end {
                            serial[p % depth] = Some(p);
                        }
                        let remaining = start + rows - end;
                        assert!(needs_prime(remaining, depth, true));
                        if needs_prime(remaining, depth, false) {
                            let cols = live_columns(end - pos, depth);
                            assert!(cols.len() <= depth);
                            for col in cols {
                                actual[(pos + col) % depth] = Some(pos + col);
                            }
                        }
                    }
                    assert_eq!(actual, serial, "start={start} width={width} rows={rows}");
                }
            }
        }
    }
}
