//! Reuse bigram and trigram embedding heads within an SSD prefill gather.

/// Build first occurrences directly in their final rows. The immutable table, shard
/// layout, head order and global decoder scale are common to this entire call.
pub(crate) fn gather<E>(histories: &[[i32; 3]], out: &mut [u16],
                        build: impl FnOnce(&[(usize, usize)], &mut [u16]) -> Result<(), E>) -> Result<(), E> {
    const WIDTH: usize = 2560;
    // ngram_uids uses only (prev1, current) for heads 0..8. A repeated
    // triplet can copy both halves after its first row has been completed.
    let mut pairs = std::collections::HashMap::with_capacity(histories.len());
    let mut triples = std::collections::HashMap::with_capacity(histories.len());
    let sources: Vec<_> = histories.iter().enumerate().map(|(i, h)| {
        let full = *triples.entry(*h).or_insert(i);
        let pair = *pairs.entry((h[1], h[2])).or_insert(i);
        (full, pair)
    }).collect();
    if pairs.len() == histories.len() { return build(&[], out); }
    build(&sources, out)?;
    // Worker writes have joined. Ascending order completes partial sources first.
    for (dst, &(full, pair)) in sources.iter().enumerate() {
        if full != dst {
            out.copy_within(full * WIDTH..(full + 1) * WIDTH, dst * WIDTH);
        } else if pair != dst {
            out.copy_within(pair * WIDTH..pair * WIDTH + WIDTH / 2, dst * WIDTH);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_and_unique_histories_match_independent_reads() {
        // Only heads 8..16 use the oldest token. The 64-row worker boundary
        // is crossed by repeats, with a late first occurrence and an unmodified tail.
        for unique in [1, 4, 97, 1024] {
            let histories: Vec<_> = (0..1024).map(|i| {
                let j = i % unique;
                [j / 16, (j / 4) % 4, j % 4]
            }).collect();
            let record = |h: &[i32; 3], head: usize, channel: usize| {
                (i32::from(head >= 8) * h[0] * 997 + h[1] * 43 + h[2] * 137 + head as i32 * 89 + channel as i32) as u16
            };
            let mut actual = vec![0xdead; histories.len() * 2560 + 1];
            let mut reads = 0;
            gather(&histories, &mut actual, |sources, out| -> Result<(), ()> {
                for (i, h) in histories.iter().enumerate() {
                    let (full, pair) = sources.get(i).copied().unwrap_or((i, i));
                    if full != i { continue; }
                    for head in (if pair == i { 0 } else { 8 })..16 {
                        reads += 2; // Separate code and scale records per head.
                        for channel in 0..160 { out[i * 2560 + head * 160 + channel] = record(h, head, channel); }
                    }
                }
                Ok(())
            }).unwrap();
            assert_eq!(reads, (unique + unique.min(16)) * 16);
            for (i, row) in actual.chunks_exact(2560).enumerate() {
                for (j, &bits) in row.iter().enumerate() { assert_eq!(bits, record(&histories[i], j / 160, j % 160)); }
            }
            assert_eq!(actual.last(), Some(&0xdead));
        }
    }
}
