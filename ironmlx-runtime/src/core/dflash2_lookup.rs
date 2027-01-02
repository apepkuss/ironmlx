//! What followed an earlier occurrence of a request's latest tokens.
//!
//! Text a request repeats (code it copies or edits, names, the fields of
//! records) lies outside the window a DFlash2 drafter reads, and far past a
//! drafter's block when the repetition is long. Where the latest tokens have
//! occurred before with enough of the same tokens in front of them, what
//! followed there is a proposal the target verifies in the draft's place.

use std::collections::HashMap;

/// Tokens of an occurrence's key.
const KEY: usize = 3;
/// Occurrences of a key that are compared, the latest ones.
const RECENT: usize = 64;
/// Tokens before an occurrence that are compared at most.
const DEPTH: usize = 32;
/// Tokens an occurrence has to share with the latest ones to be proposed:
/// of occurrences that share only the key, about half continue otherwise.
const SHARED: usize = 8;
/// Latest tokens of a history that are indexed.
const SPAN: usize = 1 << 18;

#[derive(Default)]
pub(crate) struct LookupIndex {
    /// The positions each key's last token has had, in order.
    ends: HashMap<[u32; KEY], Vec<u32>>,
    /// The history positions below this one are indexed as key ends.
    indexed: usize,
}

impl LookupIndex {
    /// Up to `most` tokens that followed the occurrence of `history`'s latest
    /// tokens before their own which shares the most tokens with them, the
    /// latest of equals. `None` without one that shares [`SHARED`].
    pub(crate) fn chain(&mut self, history: &[u32], most: usize) -> Option<Vec<u32>> {
        let len = history.len();
        if len <= SHARED || most == 0 {
            return None;
        }
        // Every occurrence that ends before the last token.
        let first = self.indexed.max(len.saturating_sub(SPAN)).max(KEY - 1);
        for end in first..len - 1 {
            let key: [u32; KEY] = history[end + 1 - KEY..=end].try_into().ok()?;
            self.ends.entry(key).or_default().push(end as u32);
        }
        self.indexed = self.indexed.max(len - 1);
        let key: [u32; KEY] = history[len - KEY..].try_into().ok()?;
        let mut best = (0, 0);
        for &end in self.ends.get(&key)?.iter().rev().take(RECENT) {
            let end = end as usize;
            let mut shared = KEY;
            while shared < DEPTH
                && end >= shared
                && history[end - shared] == history[len - 1 - shared]
            {
                shared += 1;
            }
            if shared > best.0 {
                best = (shared, end);
            }
        }
        let (shared, end) = best;
        (shared >= SHARED).then(|| history[end + 1..len.min(end + 1 + most)].to_vec())
    }
}

/// Where a chain joins a tree of `width` proposals, row `r` holding token
/// `drafted[r - 1]` after row `parents[r]` (row 0 is the anchor).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Joined {
    /// The tree's leading proposals that stay.
    pub(crate) keep: usize,
    /// The row the chain's own rows hang from.
    pub(crate) from: usize,
    /// Tokens of the chain the tree's rows already hold.
    pub(crate) shared: usize,
    /// Tokens of the chain that get rows of their own, behind the tree's.
    pub(crate) take: usize,
}

/// Joins `chain` to a tree whose proposals are in the drafter's order, best
/// first, within `most` rows: the chain shares the tree's rows as far as
/// they agree, then takes the rows the tree leaves and as many of the
/// tree's last as `trust` earns of all the rows below the shared ones, one
/// at least. No two rows after the same one hold the same token. `None`
/// where the chain adds no row.
pub(crate) fn join(
    parents: &[i32],
    drafted: &[u32],
    width: usize,
    chain: &[u32],
    most: usize,
    trust: f64,
) -> Option<Joined> {
    if most < width || parents.len() <= width || drafted.len() < width {
        return None;
    }
    let (mut from, mut shared, mut last) = (0, 0, 0);
    while let Some(row) = chain.get(shared).and_then(|&token| {
        (1..=width).find(|&row| parents[row] as usize == from && drafted[row - 1] == token)
    }) {
        (from, shared, last) = (row, shared + 1, last.max(row));
    }
    let earned = (trust * (most - last) as f64).round() as usize;
    let take = (chain.len() - shared).min(earned.max(1));
    let keep = width - take.saturating_sub(most - width).min(width - last);
    let take = take.min(most - keep);
    (take > 0).then_some(Joined {
        keep,
        from,
        shared,
        take,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chain_shares_the_trees_rows_and_takes_its_last() {
        // Rows 1-6: a path 10, 11, 12, 13 with alternatives 20 after the
        // anchor and 21 after row 1.
        let parents = [-1, 0, 1, 0, 2, 1, 4];
        let drafted = [10, 11, 20, 12, 21, 13];
        let chain = [10, 11, 12, 30, 31, 32, 33, 34, 35, 36, 37, 38];
        // Little trust: one row, the tree's last, below the shared path.
        assert_eq!(
            join(&parents, &drafted, 6, &chain, 6, 0.0),
            Some(Joined {
                keep: 5,
                from: 4,
                shared: 3,
                take: 1
            })
        );
        // Room past the tree is taken first.
        assert_eq!(
            join(&parents, &drafted, 6, &chain, 15, 0.0),
            Some(Joined {
                keep: 6,
                from: 4,
                shared: 3,
                take: 1
            })
        );
        // Full trust: every row below the shared path, which stays.
        assert_eq!(
            join(&parents, &drafted, 6, &chain, 8, 1.0),
            Some(Joined {
                keep: 4,
                from: 4,
                shared: 3,
                take: 4
            })
        );
        assert_eq!(
            join(&parents, &drafted, 6, &chain, 15, 1.0),
            Some(Joined {
                keep: 6,
                from: 4,
                shared: 3,
                take: 9
            })
        );
        // A chain that differs at once hangs from the anchor.
        assert_eq!(
            join(&parents, &drafted, 6, &[40, 41], 15, 0.5),
            Some(Joined {
                keep: 6,
                from: 0,
                shared: 0,
                take: 2
            })
        );
        // The tree holds all of the chain, or has no row to give.
        assert_eq!(join(&parents, &drafted, 6, &[10, 11, 12], 15, 1.0), None);
        assert_eq!(
            join(&parents, &drafted[..4], 4, &[10, 11, 12, 13], 4, 1.0),
            None
        );
    }

    #[test]
    fn what_followed_the_longest_shared_run_is_proposed() {
        let mut index = LookupIndex::default();
        // 100.. is a passage; it recurs after other text, then a shorter
        // look-alike of its end does.
        let passage: Vec<u32> = (100..140).collect();
        let mut history: Vec<u32> = (0..20).collect();
        history.extend(&passage);
        history.extend(200..230);
        history.extend([7, 8, 9, 118, 119, 120, 500, 501]);
        history.extend(300..320);
        assert_eq!(index.chain(&history, 15), None);
        // The request starts to repeat the passage.
        history.extend(&passage[..12]);
        assert_eq!(index.chain(&history, 15), Some(passage[12..27].to_vec()));
        // Through the look-alike's key the passage still shares more.
        history.extend(&passage[12..21]);
        assert_eq!(index.chain(&history, 4), Some(passage[21..25].to_vec()));
        // What follows ends with the history.
        history.extend(&passage[21..]);
        history.extend(200..210);
        assert_eq!(index.chain(&history, 15), Some((210..225).collect()));
    }

    #[test]
    fn a_key_alone_proposes_nothing() {
        let mut index = LookupIndex::default();
        let mut history: Vec<u32> = (0..50).collect();
        history.extend([900, 901, 10, 11, 12]);
        assert_eq!(index.chain(&history, 15), None);
        assert_eq!(index.chain(&history[..5], 15), None);
    }
}
