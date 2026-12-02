//! Residency of weights a model rebuilds after loading.
//!
//! The server pins a model's checkpoint tensors resident when its load
//! decides so (`ironmlx_runtime::core::resident_weights`). A layer that
//! later replaces some of them with a layout of its own (a fused gate/up
//! built on the first forward) frees the originals, and their pins end with
//! them; [`carry_pin`] moves the pin to the replacement.

use mlx::Array;

/// Unpin `replaced`, which the caller is about to drop, and pin
/// `replacement` when any of `replaced` was pinned: the replacement keeps
/// the residency the load decided for the originals. Returns the bytes newly
/// pinned. Best effort: an MLX error leaves the replacement unpinned.
pub fn carry_pin(replaced: &[&Array], replacement: &[&Array]) -> usize {
    let was_pinned = match mlx::memory::unpin_resident(replaced) {
        Ok(bytes) => bytes > 0,
        Err(error) => {
            tracing::warn!(%error, "weight residency not carried to rebuilt layout");
            return 0;
        }
    };
    if !was_pinned {
        return 0;
    }
    match mlx::memory::pin_resident(replacement) {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!(%error, "rebuilt weight layout not made resident");
            0
        }
    }
}
