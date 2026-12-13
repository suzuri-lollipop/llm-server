//! Plugin registry: architecture name -> factory (design principle 4).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::config::EngineConfig;
use crate::model::CausalLM;
use crate::EngineError;

/// Every model constructor has this signature: `(config, prefix)`.
pub type ModelFactory = fn(&EngineConfig, &str) -> Arc<dyn CausalLM>;

#[derive(Default)]
pub struct ModelRegistry {
    factories: HashMap<String, ModelFactory>,
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register (or replace) a factory for `arch_name`. Names are matched
    /// case-insensitively.
    pub fn register_model(&mut self, arch_name: &str, factory: ModelFactory) {
        self.factories
            .insert(arch_name.to_ascii_lowercase(), factory);
    }

    pub fn unregister_model(&mut self, arch_name: &str) -> Option<ModelFactory> {
        self.factories.remove(&arch_name.to_ascii_lowercase())
    }

    pub fn is_registered(&self, arch_name: &str) -> bool {
        self.factories.contains_key(&arch_name.to_ascii_lowercase())
    }

    pub fn architectures(&self) -> Vec<String> {
        let mut v: Vec<String> = self.factories.keys().cloned().collect();
        v.sort();
        v
    }

    /// Build a model for `config.model.architecture` under `prefix`.
    pub fn build(&self, config: &EngineConfig, prefix: &str) -> crate::Result<Arc<dyn CausalLM>> {
        let key = config.model.architecture.to_ascii_lowercase();
        let factory = self.factories.get(&key).ok_or_else(|| {
            EngineError::UnsupportedArchitecture(format!(
                "{} (registered: {})",
                config.model.architecture,
                self.architectures().join(", ")
            ))
        })?;
        Ok(factory(config, prefix))
    }
}

impl std::fmt::Debug for ModelRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.factories.keys()).finish()
    }
}

/// Process-wide registry so that model crates can register themselves from a
/// `#[ctor]`-free `install()` function and binaries can add more at runtime.
pub fn global_registry() -> &'static RwLock<ModelRegistry> {
    static REGISTRY: OnceLock<RwLock<ModelRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(ModelRegistry::new()))
}

/// Convenience: register a factory in the global registry.
pub fn register_global(arch_name: &str, factory: ModelFactory) {
    global_registry()
        .write()
        .expect("model registry poisoned")
        .register_model(arch_name, factory);
}

/// Convenience: build through the global registry.
pub fn build_global(config: &EngineConfig, prefix: &str) -> crate::Result<Arc<dyn CausalLM>> {
    let registry = global_registry().read().expect("model registry poisoned");
    registry.build(config, prefix)
}

/// A registry that can be shared across threads and mutated at runtime.
#[derive(Default, Clone)]
pub struct SharedModelRegistry {
    inner: Arc<Mutex<ModelRegistry>>,
}

impl SharedModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_model(&self, arch_name: &str, factory: ModelFactory) {
        self.inner
            .lock()
            .expect("registry poisoned")
            .register_model(arch_name, factory);
    }

    pub fn build(&self, config: &EngineConfig, prefix: &str) -> crate::Result<Arc<dyn CausalLM>> {
        let guard = self.inner.lock().expect("registry poisoned");
        guard.build(config, prefix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ModelConfig, SchedulerConfig};

    fn fake(_cfg: &EngineConfig, _prefix: &str) -> Arc<dyn CausalLM> {
        unimplemented!()
    }

    #[test]
    fn lookup_is_case_insensitive_and_errors_are_helpful() {
        let mut reg = ModelRegistry::new();
        reg.register_model("Llama", fake);
        assert!(reg.is_registered("LLAMA"));
        assert_eq!(reg.architectures(), vec!["llama".to_string()]);
        let mut other = EngineConfig::new(
            ModelConfig::tiny_test(),
            SchedulerConfig::local_default(512),
        );
        other.model.architecture = "gpt99".into();
        let err = match reg.build(&other, "") {
            Ok(_) => panic!("gpt99 must not build"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("gpt99"));
        assert!(err.to_string().contains("llama"));
    }
}
