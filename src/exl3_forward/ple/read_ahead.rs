use std::collections::HashSet;
use std::ops::Range;

/// All sixteen row addresses depend only on this history within one model.
/// Include the two preceding tokens even when the chunk starts mid-prompt.
pub(crate) fn distinct_histories(prompt: &[u32], range: Range<usize>, eos: i32) -> impl Iterator<Item = [i32; 3]> + '_ {
    let mut seen = HashSet::with_capacity(range.len());
    range.filter_map(move |i| {
        let history = [
            if i >= 2 { prompt[i - 2] as i32 } else { eos },
            if i >= 1 { prompt[i - 1] as i32 } else { eos },
            prompt[i] as i32,
        ];
        seen.insert(history).then_some(history)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefetch_preserves_histories_at_every_chunk_boundary() {
        let prompt = [4, 1, 2, 3, 1, 2, 3, 1, 2, 4];
        let mut previous = [97, 97];
        let histories: Vec<_> = prompt.iter().map(|&token| {
            let row = [previous[0], previous[1], token as i32];
            previous = [previous[1], token as i32];
            row
        }).collect();
        for start in 0..=prompt.len() {
            for end in start..=prompt.len() {
                let expected: HashSet<_> = histories[start..end].iter().copied().collect();
                let actual: Vec<_> = distinct_histories(&prompt, start..end, 97).collect();
                assert_eq!(actual.len(), expected.len());
                assert_eq!(actual.into_iter().collect::<HashSet<_>>(), expected);
            }
        }
    }
}
