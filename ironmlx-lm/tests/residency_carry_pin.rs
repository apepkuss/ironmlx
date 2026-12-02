//! `carry_pin` moves a pin from replaced weights to their replacement, and
//! pins nothing when the replaced weights were not pinned. One test: the
//! pin counters are process-wide.

use ironmlx_lm::core::residency::carry_pin;
use mlx::{Array, Dtype};

fn evaluated(rows: i32) -> Array {
    let array = Array::zeros([rows, 1024], Dtype::Float32).expect("zeros");
    array.eval().expect("eval");
    array
}

#[test]
fn replacement_keeps_the_residency_of_what_it_replaces() {
    let gate = evaluated(1024);
    let up = evaluated(1024);
    let fused = evaluated(2048);
    mlx::transforms::synchronize().expect("synchronize");
    let before = mlx::memory::pinned_bytes();

    // Not pinned: the replacement is not pinned either.
    assert_eq!(carry_pin(&[&gate, &up], &[&fused]), 0);
    assert_eq!(mlx::memory::pinned_bytes(), before);

    let pinned = mlx::memory::pin_resident(&[&gate, &up]).expect("pin");
    if pinned == 0 {
        // No Metal residency sets on this machine (older macOS or GPU).
        return;
    }
    let carried = carry_pin(&[&gate, &up], &[&fused]);
    assert_eq!(carried, pinned);
    assert_eq!(mlx::memory::pinned_bytes(), before + carried);
    assert_eq!(
        mlx::memory::unpin_resident(&[&gate, &up]).expect("unpin"),
        0,
        "the replaced weights are no longer pinned"
    );

    drop(fused);
    mlx::transforms::synchronize().expect("synchronize");
    assert_eq!(mlx::memory::pinned_bytes(), before);
}
