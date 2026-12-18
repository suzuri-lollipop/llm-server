//! Fast per-sequence n-gram suffix drafter for speculative decoding.
//!
//! Indexes every 3-gram in a sequence's prompt + generated history into a bounded
//! ring of recent end positions, enabling O(1) longest-suffix continuation lookup
//! (up to 7 draft tokens / window 8) at < 5 us CPU cost. Used both for:
//!
//! * **Pure lookup bypass**: skips the neural DFly2 drafter when a long exact
//!   suffix match (`match_len >= 5`) already predicts `>= 4` tokens (e.g. code,
//!   JSON keys, repeated identifiers, multi-turn quoting).
//! * **Hybrid DFly2 extension**: extends a DFly2 neural draft (capped at 5
//!   tokens) up to 7 draft tokens when the virtual tail `history + dfly_drafts`
//!   lands on a previously seen phrase.

use std::collections::HashMap;

/// Maximum recent occurrences stored per 3-gram hash bucket (bounds lookup cost
/// to O(1) even on 131K-token contexts).
const MAX_BUCKET_POS: usize = 32;
/// Maximum backward match verification depth.
const MAX_MATCH_DEPTH: usize = 32;
/// High bit marking synthetic multimodal placeholder tokens (never drafted or indexed).
const SYNTHETIC_TOKEN_BIT: u32 = 0x8000_0000;

#[inline]
fn hash_trigram(a: u32, b: u32, c: u32) -> u64 {
    let mut h = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = h.rotate_left(27) ^ (c as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[derive(Clone, Debug, Default)]
pub struct SuffixDrafter {
    tokens: Vec<u32>,
    /// Map from 3-gram hash `(t[i-2], t[i-1], t[i])` to recent end indices `i`.
    index: HashMap<u64, Vec<u32>>,
}

impl SuffixDrafter {
    pub fn new(prompt: &[u32]) -> Self {
        let mut s = Self {
            tokens: Vec::with_capacity(prompt.len() + 64),
            index: HashMap::with_capacity(prompt.len().min(65536)),
        };
        s.extend(prompt);
        s
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn push_token(&mut self, tok: u32) {
        let idx = self.tokens.len();
        self.tokens.push(tok);
        if idx >= 2 {
            let a = self.tokens[idx - 2];
            let b = self.tokens[idx - 1];
            if ((a | b | tok) & SYNTHETIC_TOKEN_BIT) != 0 {
                return;
            }
            let h = hash_trigram(a, b, tok);
            let entry = self.index.entry(h).or_default();
            if entry.len() >= MAX_BUCKET_POS {
                entry.remove(0);
            }
            entry.push(idx as u32);
        }
    }

    pub fn extend(&mut self, toks: &[u32]) {
        for &t in toks {
            self.push_token(t);
        }
    }

    /// Incrementally synchronize with the sequence's exact `prompt + generated`
    /// token stream (only appends newly committed tokens; rebuilds only on rare
    /// divergence such as preemption).
    pub fn sync_tokens(&mut self, prompt: &[u32], generated: &[u32]) {
        let total = prompt.len() + generated.len();
        if self.tokens.len() > total {
            self.tokens.clear();
            self.index.clear();
        }
        let cur = self.tokens.len();
        if cur < prompt.len() {
            self.extend(&prompt[cur..]);
            self.extend(generated);
        } else {
            let gen_have = cur - prompt.len();
            if gen_have < generated.len() {
                self.extend(&generated[gen_have..]);
            }
        }
    }

    /// Propose up to `max_drafts` continuation tokens matching the suffix of
    /// `self.tokens + extra_tail`.
    ///
    /// Returns `Some((drafts, match_len))` where `match_len >= min_match` is the
    /// exact matched suffix length, preferring the longest match and breaking ties
    /// by the most recent occurrence.
    pub fn draft(
        &self,
        extra_tail: &[u32],
        min_match: usize,
        max_drafts: usize,
    ) -> Option<(Vec<u32>, usize)> {
        if max_drafts == 0 || min_match < 3 {
            return None;
        }
        let base_len = self.tokens.len();
        let full_len = base_len + extra_tail.len();
        if full_len < min_match || base_len < 3 {
            return None;
        }
        let tok_at = |i: usize| -> u32 {
            if i < base_len {
                self.tokens[i]
            } else {
                extra_tail[i - base_len]
            }
        };
        let a = tok_at(full_len - 3);
        let b = tok_at(full_len - 2);
        let c = tok_at(full_len - 1);
        if ((a | b | c) & SYNTHETIC_TOKEN_BIT) != 0 {
            return None;
        }
        let h = hash_trigram(a, b, c);
        let candidates = self.index.get(&h)?;

        let mut best_pos: Option<usize> = None;
        let mut best_match = min_match - 1;
        // Iterate newest -> oldest so ties naturally keep the most recent match.
        for &pos_u32 in candidates.iter().rev() {
            let pos = pos_u32 as usize;
            // Must have at least 1 continuation token strictly inside history and
            // cannot match the tail's own final position.
            if pos + 1 >= base_len || (extra_tail.is_empty() && pos + 1 >= full_len) {
                continue;
            }
            if pos < 2 {
                continue;
            }
            if self.tokens[pos] != c || self.tokens[pos - 1] != b || self.tokens[pos - 2] != a {
                continue;
            }
            let max_check = (pos + 1).min(full_len).min(MAX_MATCH_DEPTH);
            let mut mlen = 3usize;
            while mlen < max_check && self.tokens[pos - mlen] == tok_at(full_len - 1 - mlen) {
                mlen += 1;
            }
            if mlen > best_match {
                best_match = mlen;
                best_pos = Some(pos);
                if mlen == MAX_MATCH_DEPTH {
                    break;
                }
            }
        }
        let pos = best_pos?;
        let avail = base_len - (pos + 1);
        let mut take = avail.min(max_drafts);
        let slice = &self.tokens[pos + 1..pos + 1 + take];
        if let Some(first_syn) = slice.iter().position(|&t| (t & SYNTHETIC_TOKEN_BIT) != 0) {
            take = first_syn;
        }
        if take == 0 {
            return None;
        }
        Some((self.tokens[pos + 1..pos + 1 + take].to_vec(), best_match))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_longest_and_most_recent_suffix_match() {
        // Pattern [1,2,3] followed by [99,98], later [0,1,2,3] followed by [10,11,12,13]
        let mut d =
            SuffixDrafter::new(&[1, 2, 3, 99, 98, 0, 1, 2, 3, 10, 11, 12, 13, 50, 0, 1, 2, 3]);
        let (out, mlen) = d.draft(&[], 3, 7).expect("match");
        assert_eq!(mlen, 4);
        assert_eq!(out, vec![10, 11, 12, 13, 50, 0, 1]);

        // Test hybrid virtual tail continuation
        let (ext, mlen2) = d.draft(&[10, 11], 4, 4).expect("hybrid match");
        assert_eq!(mlen2, 6);
        assert_eq!(ext, vec![12, 13, 50, 0]);

        // Incremental sync appends only new generated tokens
        d.sync_tokens(
            &[1, 2, 3, 99, 98, 0, 1, 2, 3, 10, 11, 12, 13, 50, 0, 1, 2, 3],
            &[10, 11, 12],
        );
        assert_eq!(d.len(), 21);
        let (out3, mlen3) = d.draft(&[], 3, 3).expect("after sync");
        assert!(mlen3 >= 6);
        assert_eq!(out3, vec![13, 50, 0]);
    }
}
