//! Radix-tree prefix cache (RadixAttention style).
//!
//! Sharing granularity is one KV block: every node key starts at a block
//! boundary and spans whole blocks, and children are keyed by their *first
//! block* (not their first token). A sequence therefore matches a node only
//! when it shares the complete first block, which keeps block ownership
//! unambiguous: node `i` owns blocks `[i*bs, (i+1)*bs)` of its key.
//!
//! A node is evictable (LRU over leaves) when no running sequence holds a
//! lock on it (`ref_count == 0`).

use std::collections::HashMap;

use crate::BlockPool;

#[derive(Debug, Clone)]
struct Node {
    /// Token segment starting at a block boundary after the parent.
    key: Vec<u32>,
    /// `key.len() / block_size` blocks.
    blocks: Vec<i32>,
    /// Running sequences that matched this node (locks against eviction).
    ref_count: usize,
    last_access: u64,
    /// First block of a child -> child id.
    children: HashMap<Vec<u32>, usize>,
    parent: Option<usize>,
}

#[derive(Debug, Default, Clone)]
pub struct RadixStats {
    pub cached_tokens: usize,
    pub cached_blocks: usize,
    pub nodes: usize,
    pub evictions: u64,
    pub queries: u64,
    pub hit_tokens: u64,
    pub total_query_tokens: u64,
}

pub struct RadixCache {
    nodes: Vec<Node>,
    free: Vec<usize>,
    block_size: usize,
    clock: u64,
    pub stats: RadixStats,
}

impl RadixCache {
    pub fn new(block_size: usize) -> Self {
        Self {
            nodes: vec![Node {
                key: Vec::new(),
                blocks: Vec::new(),
                ref_count: 0,
                last_access: 0,
                children: HashMap::new(),
                parent: None,
            }],
            free: Vec::new(),
            block_size: block_size.max(1),
            clock: 0,
            stats: RadixStats::default(),
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn stats(&self) -> &RadixStats {
        &self.stats
    }

    /// Read-only length (in tokens, block-aligned) of the longest cached prefix
    /// matching `tokens` without modifying LRU state or refcounts.
    pub fn prefix_match_len(&self, tokens: &[u32]) -> usize {
        let mut node = 0usize;
        let mut matched = 0usize;
        while let Some((child, common)) = self.child_of(node, tokens, matched) {
            if common == 0 {
                break;
            }
            matched += common;
            if common < self.nodes[child].key.len() {
                break;
            }
            node = child;
        }
        matched
    }

    /// Number of currently evictable (unlocked subtree) blocks held by the cache.
    pub fn evictable_blocks(&self) -> usize {
        self.evictable_in(0).1
    }

    fn evictable_in(&self, id: usize) -> (bool, usize) {
        let mut all_children_free = true;
        let mut total = 0usize;
        for &child in self.nodes[id].children.values() {
            let (cf, cb) = self.evictable_in(child);
            all_children_free &= cf;
            total += cb;
        }
        if id != 0 && self.nodes[id].ref_count == 0 && all_children_free {
            total += self.nodes[id].blocks.len();
            (true, total)
        } else {
            (false, total)
        }
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn alloc_node(&mut self, node: Node) -> usize {
        if let Some(i) = self.free.pop() {
            self.nodes[i] = node;
            i
        } else {
            self.nodes.push(node);
            self.nodes.len() - 1
        }
    }

    fn child_of(&self, node: usize, tokens: &[u32], pos: usize) -> Option<(usize, usize)> {
        let bs = self.block_size;
        if pos + bs > tokens.len() {
            return None;
        }
        let child = *self.nodes[node].children.get(&tokens[pos..pos + bs])?;
        // longest common prefix, truncated to whole blocks
        let key = &self.nodes[child].key;
        let mut common = 0usize;
        while common < key.len()
            && pos + common < tokens.len()
            && key[common] == tokens[pos + common]
        {
            common += 1;
        }
        Some((child, common / bs * bs))
    }

    /// Longest cached block-aligned prefix of `tokens`.
    ///
    /// Returns the matched token count (a multiple of the block size) and the
    /// blocks holding its KV. The caller becomes an owner of those blocks
    /// through its own block table and holds a lock on the matched nodes.
    pub fn prefix_match(&mut self, tokens: &[u32], pool: &mut BlockPool) -> (usize, Vec<i32>) {
        self.stats.queries += 1;
        self.stats.total_query_tokens += tokens.len() as u64;
        let now = self.tick();
        let _bs = self.block_size;
        let mut node = 0usize;
        let mut matched = 0usize;
        let mut blocks = Vec::new();
        while let Some((child, common)) = self.child_of(node, tokens, matched) {
            if common == 0 {
                break;
            }
            if common < self.nodes[child].key.len() {
                self.split_node(child, common);
            }
            self.nodes[child].last_access = now;
            self.nodes[child].ref_count += 1;
            blocks.extend_from_slice(&self.nodes[child].blocks);
            matched += common;
            node = child;
        }
        for &b in &blocks {
            pool.increase_ref(b).expect("cached block must be live");
        }
        self.stats.hit_tokens += matched as u64;
        (matched, blocks)
    }

    /// Lock the nodes covering `tokens` from token offset `from` on, so they
    /// cannot be evicted while the owning sequence runs. The caller must later
    /// call [`release_match`] for the same prefix.
    pub fn lock_prefix(&mut self, tokens: &[u32], from: usize) {
        let _bs = self.block_size;
        let mut node = 0usize;
        let mut pos = 0usize;
        while let Some((child, common)) = self.child_of(node, tokens, pos) {
            if common == 0 {
                return;
            }
            if common < self.nodes[child].key.len() {
                self.split_node(child, common);
            }
            if pos < from && pos + common > from {
                self.split_node(child, from - pos);
            }
            let step = self.nodes[child].key.len();
            if pos >= from {
                self.nodes[child].ref_count += 1;
            }
            pos += step;
            node = child;
            if pos >= tokens.len() {
                return;
            }
        }
    }

    /// Release the node locks taken by [`prefix_match`] / [`lock_prefix`] on
    /// `tokens[..matched]`. Block references live in the sequence's block
    /// table and are released by freeing that table.
    pub fn release_match(
        &mut self,
        tokens: &[u32],
        matched: usize,
        _blocks: &[i32],
        _pool: &mut BlockPool,
    ) {
        let mut node = 0usize;
        let mut pos = 0usize;
        while pos < matched {
            let Some((child, common)) = self.child_of(node, tokens, pos) else {
                break;
            };
            if common == 0 {
                break;
            }
            let need = matched - pos;
            if common < self.nodes[child].key.len() || need < self.nodes[child].key.len() {
                let split_at = common.min(need);
                if split_at > 0 && split_at < self.nodes[child].key.len() {
                    self.split_node(child, split_at);
                }
            }
            pos += self.nodes[child].key.len();
            node = child;
            self.nodes[node].ref_count = self.nodes[node].ref_count.saturating_sub(1);
        }
    }

    /// Cache the full blocks of a sequence (`tokens.len()` is truncated to
    /// whole blocks). The tree takes one reference on every inserted block.
    pub fn insert(&mut self, tokens: &[u32], blocks: &[i32], pool: &mut BlockPool) {
        let bs = self.block_size;
        let full = (tokens.len() / bs).min(blocks.len());
        if full == 0 {
            return;
        }
        let now = self.tick();
        let mut node = 0usize;
        let mut pos = 0usize;
        while pos < full * bs {
            match self.child_of(node, tokens, pos) {
                Some((child, common)) if common > 0 => {
                    if common < self.nodes[child].key.len() {
                        self.split_node(child, common);
                    }
                    self.nodes[child].last_access = now;
                    pos += self.nodes[child].key.len();
                    node = child;
                }
                _ => {
                    // new branch: one node per remaining run of blocks
                    let take = full * bs - pos;
                    let key = tokens[pos..pos + take].to_vec();
                    let node_blocks = blocks[pos / bs..(pos + take) / bs].to_vec();
                    for &b in &node_blocks {
                        pool.increase_ref(b).expect("inserting live blocks");
                    }
                    self.stats.nodes += 1;
                    self.stats.cached_tokens += take;
                    self.stats.cached_blocks += node_blocks.len();
                    let id = self.alloc_node(Node {
                        key,
                        blocks: node_blocks,
                        ref_count: 0,
                        last_access: now,
                        children: HashMap::new(),
                        parent: Some(node),
                    });
                    let first = tokens[pos..pos + bs].to_vec();
                    self.nodes[node].children.insert(first, id);
                    pos += take;
                    node = id;
                }
            }
        }
    }

    /// Split `id` into a node holding the first `at` tokens (block aligned)
    /// and a child holding the rest.
    fn split_node(&mut self, id: usize, at: usize) {
        debug_assert!(at.is_multiple_of(self.block_size) && at > 0);
        let nb = at / self.block_size;
        let right_key = self.nodes[id].key[at..].to_vec();
        let right_blocks = self.nodes[id].blocks[nb..].to_vec();
        // every sequence that matched this node also matched the right part
        let right_ref = self.nodes[id].ref_count;
        let right = Node {
            key: right_key,
            blocks: right_blocks,
            ref_count: right_ref,
            last_access: self.nodes[id].last_access,
            children: std::mem::take(&mut self.nodes[id].children),
            parent: Some(id),
        };
        let right_id = self.alloc_node(right);
        // the moved children now hang under the right node
        let moved: Vec<usize> = self.nodes[right_id].children.values().copied().collect();
        for c in moved {
            self.nodes[c].parent = Some(right_id);
        }
        self.nodes[id].key.truncate(at);
        self.nodes[id].blocks.truncate(nb);
        let first = self.nodes[right_id].key[..self.block_size].to_vec();
        self.nodes[id].children.insert(first, right_id);
        self.stats.nodes += 1;
    }

    /// Evict up to `num_blocks` blocks of unreferenced leaves (LRU).
    /// Returns the number of blocks dropped from the cache.
    pub fn evict(&mut self, num_blocks: usize, pool: &mut BlockPool) -> usize {
        let mut freed = 0usize;
        while freed < num_blocks {
            let mut victim: Option<usize> = None;
            for (i, n) in self.nodes.iter().enumerate() {
                if i == 0 || n.ref_count > 0 || !n.children.is_empty() || n.blocks.is_empty() {
                    continue;
                }
                if victim.is_none_or(|v| n.last_access < self.nodes[v].last_access) {
                    victim = Some(i);
                }
            }
            let Some(v) = victim else { break };
            let blocks = std::mem::take(&mut self.nodes[v].blocks);
            let key_len = self.nodes[v].key.len();
            freed += blocks.len();
            self.stats.evictions += 1;
            self.stats.nodes = self.stats.nodes.saturating_sub(1);
            self.stats.cached_tokens = self.stats.cached_tokens.saturating_sub(key_len);
            self.stats.cached_blocks = self.stats.cached_blocks.saturating_sub(blocks.len());
            let parent = self.nodes[v].parent.unwrap_or(0);
            let first = self.nodes[v].key[..self.block_size].to_vec();
            self.nodes[parent].children.remove(&first);
            self.nodes[v].key.clear();
            self.nodes[v].children.clear();
            self.free.push(v);
            for b in blocks {
                pool.decrease_ref(b);
            }
        }
        freed
    }

    /// Drop every cached prefix (model swap). Blocks still referenced by
    /// running sequences stay alive through their own references.
    pub fn reset(&mut self, pool: &mut BlockPool) {
        for i in 1..self.nodes.len() {
            let n = &mut self.nodes[i];
            if n.blocks.is_empty() {
                continue;
            }
            let blocks = std::mem::take(&mut n.blocks);
            for b in blocks {
                pool.decrease_ref(b);
            }
        }
        self.nodes.truncate(1);
        self.nodes[0].children.clear();
        self.free.clear();
        self.stats = RadixStats::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bs() -> usize {
        4
    }

    fn table(pool: &mut BlockPool, n: usize) -> crate::KvBlockTable {
        let mut t = crate::KvBlockTable::new();
        t.ensure_capacity(pool, n, bs()).unwrap();
        t
    }

    #[test]
    fn match_insert_evict() {
        let mut pool = BlockPool::new(16);
        let mut cache = RadixCache::new(bs());
        let prompt: Vec<u32> = (0..12).collect(); // 3 blocks
        let (m, _) = cache.prefix_match(&prompt, &mut pool);
        assert_eq!(m, 0);
        let mut t = table(&mut pool, 12);
        let blocks = t.blocks.clone();
        cache.insert(&prompt, &blocks, &mut pool);
        assert_eq!(cache.stats().cached_blocks, 3);
        assert_eq!(pool.ref_count(blocks[0]), 2);
        let (m2, got) = cache.prefix_match(&prompt[..10], &mut pool);
        assert_eq!(m2, 8); // only full blocks
        assert_eq!(got, blocks[..2]);
        assert_eq!(pool.ref_count(blocks[0]), 3);
        // a prompt sharing only the first block
        let mut other = prompt[..4].to_vec();
        other.extend([99, 100, 101, 102, 103, 104, 105, 106]);
        let (m3, got3) = cache.prefix_match(&other, &mut pool);
        assert_eq!(m3, 4);
        assert_eq!(got3, blocks[..1]);
        // [0..12] was split into [0..4] (locked by all three matches), [4..8]
        // (locked by the first two) and [8..12] (unlocked)
        assert_eq!(cache.stats().nodes, 3);
        // only the unlocked tail [8..12] can go while locks are held
        assert_eq!(cache.evict(10, &mut pool), 1);
        cache.release_match(&prompt[..10], m2, &got, &mut pool);
        cache.release_match(&other, m3, &got3, &mut pool);
        // the matches held one block reference each through their tables
        let mut m1 = crate::KvBlockTable::from_blocks(got);
        let mut m2t = crate::KvBlockTable::from_blocks(got3);
        m1.free(&mut pool);
        m2t.free(&mut pool);
        // eviction drops the cache's references; `t` keeps the blocks alive
        assert_eq!(cache.evict(10, &mut pool), 2);
        assert_eq!(cache.stats().cached_blocks, 0);
        assert_eq!(pool.num_free_blocks(), 13);
        t.free(&mut pool);
        assert_eq!(pool.num_free_blocks(), 16);
    }

    #[test]
    fn divergent_first_block_never_matches() {
        let mut pool = BlockPool::new(16);
        let mut cache = RadixCache::new(bs());
        let a: Vec<u32> = (0..8).collect();
        let t = table(&mut pool, 8);
        cache.insert(&a, &t.blocks.clone(), &mut pool);
        // shares only the first token: no block can be shared, and insert
        // must not loop or corrupt the tree
        let b: Vec<u32> = [0, 50, 51, 52, 53, 54, 55, 56].into_iter().collect();
        let (m, _) = cache.prefix_match(&b, &mut pool);
        assert_eq!(m, 0);
        let u = table(&mut pool, 8);
        cache.insert(&b, &u.blocks.clone(), &mut pool);
        assert_eq!(cache.stats().cached_blocks, 4);
        assert_eq!(cache.stats().nodes, 2);
        let (ma, _) = cache.prefix_match(&a, &mut pool);
        assert_eq!(ma, 8);
        let (mb, _) = cache.prefix_match(&b, &mut pool);
        assert_eq!(mb, 8);
    }

    #[test]
    fn insert_splits_existing_node() {
        let mut pool = BlockPool::new(16);
        let mut cache = RadixCache::new(bs());
        let a: Vec<u32> = (0..8).collect();
        let t = table(&mut pool, 8);
        cache.insert(&a, &t.blocks.clone(), &mut pool);
        // b diverges in the second block
        let b: Vec<u32> = [0, 1, 2, 3, 50, 51, 52, 53].into_iter().collect();
        let mut u = table(&mut pool, 8);
        // give u the shared first block
        pool.decrease_ref(u.blocks[0]);
        u.blocks[0] = t.blocks[0];
        pool.increase_ref(t.blocks[0]).unwrap();
        cache.insert(&b, &u.blocks.clone(), &mut pool);
        assert_eq!(cache.stats().cached_blocks, 3);
        assert_eq!(cache.stats().nodes, 3);
        let (m, _) = cache.prefix_match(&a, &mut pool);
        assert_eq!(m, 8);
        let (m2, _) = cache.prefix_match(&b, &mut pool);
        assert_eq!(m2, 8);
    }

    #[test]
    fn lock_prefix_splits_at_from_and_reset_truncates_nodes() {
        let mut pool = BlockPool::new(16);
        let mut cache = RadixCache::new(bs());
        let p: Vec<u32> = (0..8).collect();
        let mut t = table(&mut pool, 8);
        cache.insert(&p, &t.blocks.clone(), &mut pool);
        assert_eq!(cache.stats().nodes, 1);
        cache.lock_prefix(&p, 4);
        assert_eq!(cache.stats().nodes, 2);
        cache.release_match(&p, 8, &[], &mut pool);
        cache.reset(&mut pool);
        assert_eq!(cache.nodes.len(), 1);
        assert_eq!(cache.stats().nodes, 0);
        assert_eq!(cache.stats().cached_blocks, 0);
        t.free(&mut pool);
        assert_eq!(pool.num_free_blocks(), 16);
    }
}
