//! Qwen3.8 Flash-Next checkpoint configuration.
pub use crate::models::flash_core::config::{FlashRope, FlashTextConfig};
use anyhow::Result;

/// Parse a Flash-Next `config.json`; any other checkpoint is an error.
pub fn from_root(root: &serde_json::Value) -> Result<FlashTextConfig> {
    FlashTextConfig::parse(root, "qwen4_exp", "qwen4_exp_text")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_a_qwen4_checkpoint() {
        let root: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/qwen4_moe/config.json"
        ))
        .unwrap();
        assert!(from_root(&root).is_err());
    }
}
