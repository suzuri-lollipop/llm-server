//! Logical KV block management.
//!
//! The *physical* pages live inside a [`engine_core::ComputeBackend`]; this
//! crate only decides which logical block ids each sequence may use and how
//! many owners each block has (a running sequence, a cached prefix, or both).

use std::collections::VecDeque;

pub mod radix;

pub use radix::{RadixCache, RadixStats};

use engine_core::{ComputeBackend, EngineError, Result};

/// Free-list + reference counts of the KV block pool.
#[derive(Debug, Clone)]
pub struct BlockPool {
    num_blocks: usize,
    free: VecDeque<i32>,
    refcounts: Vec<u32>,
    /// Total allocations served so far (metrics).
    pub total_allocations: u64,
}

impl BlockPool {
    pub fn new(num_blocks: usize) -> Self {
        Self {
            num_blocks,
            free: (0..num_blocks as i32).collect(),
            refcounts: vec![0; num_blocks],
            total_allocations: 0,
        }
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn num_free_blocks(&self) -> usize {
        self.free.len()
    }

    /// Number of blocks with at least one owner.
    pub fn num_used_blocks(&self) -> usize {
        self.num_blocks - self.free.len()
    }

    pub fn ref_count(&self, block: i32) -> u32 {
        self.refcounts.get(block as usize).copied().unwrap_or(0)
    }

    /// Take an unowned block and give it its first owner.
    pub fn allocate(&mut self) -> Option<i32> {
        let b = self.free.pop_front()?;
        self.refcounts[b as usize] = 1;
        self.total_allocations += 1;
        Some(b)
    }

    /// Add an owner. Fails if the block is not live.
    pub fn increase_ref(&mut self, block: i32) -> Result<()> {
        let rc = self
            .refcounts
            .get_mut(block as usize)
            .ok_or_else(|| EngineError::InvalidArgument(format!("block {block} out of range")))?;
        if *rc == 0 {
            return Err(EngineError::InvalidArgument(format!(
                "block {block} is not live"
            )));
        }
        *rc += 1;
        Ok(())
    }

    /// Remove an owner. Returns `true` when the block became free.
    pub fn decrease_ref(&mut self, block: i32) -> bool {
        if block < 0 {
            return false;
        }
        let Some(rc) = self.refcounts.get_mut(block as usize) else {
            return false;
        };
        if *rc == 0 {
            debug_assert!(false, "double decrease_ref on free block {block}");
            return false;
        }
        *rc -= 1;
        if *rc == 0 {
            self.free.push_back(block);
            true
        } else {
            false
        }
    }
}

/// Blocks of one sequence. `blocks[i]` holds positions `[i*bs, (i+1)*bs)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KvBlockTable {
    pub blocks: Vec<i32>,
}

impl KvBlockTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_blocks(blocks: Vec<i32>) -> Self {
        Self { blocks }
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Capacity in tokens.
    pub fn capacity(&self, block_size: usize) -> usize {
        self.blocks.len() * block_size
    }

    pub fn block_of(&self, pos: usize, block_size: usize) -> Result<i32> {
        self.blocks
            .get(pos / block_size)
            .copied()
            .ok_or_else(|| EngineError::KvCacheFull {
                needed: pos / block_size + 1,
                available: self.blocks.len(),
            })
    }

    /// Physical cache slot of position `pos`.
    pub fn slot_of(&self, pos: usize, block_size: usize) -> Result<i32> {
        Ok(self.block_of(pos, block_size)? * block_size as i32 + (pos % block_size) as i32)
    }

    /// Make sure `num_tokens` positions have a block, allocating as needed.
    /// Returns the number of newly allocated blocks.
    pub fn ensure_capacity(
        &mut self,
        pool: &mut BlockPool,
        num_tokens: usize,
        block_size: usize,
    ) -> Result<usize> {
        let needed = num_tokens.div_ceil(block_size);
        let mut allocated = 0;
        while self.blocks.len() < needed {
            match pool.allocate() {
                Some(b) => {
                    self.blocks.push(b);
                    allocated += 1;
                }
                None => {
                    // roll back what we just took so the caller sees a clean state
                    for _ in 0..allocated {
                        let b = self.blocks.pop().unwrap();
                        pool.decrease_ref(b);
                    }
                    return Err(EngineError::KvCacheFull {
                        needed: needed - self.blocks.len(),
                        available: pool.num_free_blocks(),
                    });
                }
            }
        }
        Ok(allocated)
    }

    /// Release every block back to the pool (one owner each).
    pub fn free(&mut self, pool: &mut BlockPool) {
        for b in self.blocks.drain(..) {
            pool.decrease_ref(b);
        }
    }

    /// Truncate to `num_tokens` of capacity, releasing the tail.
    pub fn truncate(&mut self, pool: &mut BlockPool, num_tokens: usize, block_size: usize) {
        let keep = num_tokens.div_ceil(block_size);
        while self.blocks.len() > keep {
            let b = self.blocks.pop().unwrap();
            pool.decrease_ref(b);
        }
    }

    /// Share the blocks of `src` covering `num_tokens` positions and add an
    /// owner for each (fork / parallel sampling). The last block is shared
    /// too; call [`Self::copy_on_write_last`] before writing into it.
    pub fn fork_from(
        &mut self,
        pool: &mut BlockPool,
        src: &KvBlockTable,
        num_tokens: usize,
        block_size: usize,
    ) -> Result<()> {
        let n = num_tokens.div_ceil(block_size).min(src.blocks.len());
        for &b in &src.blocks[..n] {
            pool.increase_ref(b)?;
            self.blocks.push(b);
        }
        Ok(())
    }

    /// If the last block has other owners, give this table a private copy of
    /// it through the backend's forward stream.
    pub fn copy_on_write_last(
        &mut self,
        pool: &mut BlockPool,
        backend: &dyn ComputeBackend,
    ) -> Result<bool> {
        let Some(&last) = self.blocks.last() else {
            return Ok(false);
        };
        if pool.ref_count(last) <= 1 {
            return Ok(false);
        }
        let fresh = pool.allocate().ok_or(EngineError::KvCacheFull {
            needed: 1,
            available: 0,
        })?;
        backend.kv_copy_blocks(&[last], &[fresh])?;
        pool.decrease_ref(last);
        *self.blocks.last_mut().unwrap() = fresh;
        Ok(true)
    }

    /// Fill a flat row-major block table buffer for the backend.
    pub fn write_table(&self, out: &mut [i32]) {
        let n = out.len().min(self.blocks.len());
        out[..n].copy_from_slice(&self.blocks[..n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_refcounts() {
        let mut p = BlockPool::new(3);
        let a = p.allocate().unwrap();
        let b = p.allocate().unwrap();
        assert_eq!(p.num_free_blocks(), 1);
        p.increase_ref(a).unwrap();
        assert!(!p.decrease_ref(a));
        assert!(p.decrease_ref(a));
        assert_eq!(p.num_free_blocks(), 2);
        let mut t = KvBlockTable::new();
        t.blocks.push(b);
        t.free(&mut p);
        assert_eq!(p.num_free_blocks(), 3);
        // Negative / out-of-range ids must be ignored without panicking or double-freeing.
        assert!(!p.decrease_ref(-1));
        assert!(!p.decrease_ref(99));
        assert_eq!(p.num_free_blocks(), 3);
    }

    #[test]
    fn ensure_capacity_rolls_back() {
        let mut p = BlockPool::new(2);
        let mut t = KvBlockTable::new();
        assert!(t.ensure_capacity(&mut p, 33, 16).is_err()); // 3 needed, 2 available
                                                             // the call above fails and rolls back: nothing allocated
        assert_eq!(p.num_free_blocks(), 2);
        assert!(t.is_empty());
        assert_eq!(t.ensure_capacity(&mut p, 32, 16).unwrap(), 2);
        assert_eq!(t.slot_of(17, 16).unwrap(), t.blocks[1] * 16 + 1);
        assert_eq!(p.num_free_blocks(), 0);
        assert!(t.ensure_capacity(&mut p, 33, 16).is_err());
        assert_eq!(p.num_free_blocks(), 0);
    }
}
