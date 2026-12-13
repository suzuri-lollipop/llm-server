//! `KVConnector`: the reserved extension point for Prefill-Decode
//! disaggregation (plan 3.1-3).
//!
//! On a single node the connector is a no-op: KV pages never leave the
//! backend that owns them. A future multi-node / multi-GPU deployment plugs
//! in a connector that transfers the pages of a sequence between a prefill
//! worker and a decode worker at the scheduler boundary. The scheduler holds
//! a connector so that admitting / preempting a sequence can later trigger
//! send / receive without changing the scheduling logic.
//!
//! This is intentionally minimal: the interface is fixed now so that adding
//! PD disaggregation does not break the scheduler signature (the same
//! "reserve the extension point" principle as `ModelRegistry`).

use engine_core::Result;

/// Transfer of paged KV between engine instances.
pub trait KVConnector: Send + Sync {
    /// Human-readable name (for logs / metrics).
    fn name(&self) -> &'static str;

    /// Send the KV blocks of `request_id` (positions `0..num_tokens`) to the
    /// decode side. No-op on a single node.
    fn send_kv(&self, request_id: u64, blocks: &[i32], num_tokens: usize) -> Result<()>;

    /// Receive KV blocks for `request_id` from the prefill side into `blocks`.
    /// No-op on a single node (the local prefill already produced them).
    fn recv_kv(&self, request_id: u64, blocks: &mut [i32], num_tokens: usize) -> Result<()>;

    /// Release any connector-side resources held for a finished request.
    fn finish(&self, request_id: u64) -> Result<()>;
}

/// Single-node no-op connector (the default).
#[derive(Default, Clone, Copy)]
pub struct NoopKVConnector;

impl KVConnector for NoopKVConnector {
    fn name(&self) -> &'static str {
        "noop"
    }
    fn send_kv(&self, _request_id: u64, _blocks: &[i32], _num_tokens: usize) -> Result<()> {
        Ok(())
    }
    fn recv_kv(&self, _request_id: u64, _blocks: &mut [i32], _num_tokens: usize) -> Result<()> {
        Ok(())
    }
    fn finish(&self, _request_id: u64) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noop_connector_is_inert() {
        let c = NoopKVConnector;
        assert_eq!(c.name(), "noop");
        let mut blocks = [0i32, 1];
        c.send_kv(1, &blocks, 8).unwrap();
        c.recv_kv(1, &mut blocks, 8).unwrap();
        c.finish(1).unwrap();
        assert_eq!(blocks, [0, 1]);
    }
}
