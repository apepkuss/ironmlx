//! Exporting an immutable block for its SSD store must not leave the page
//! pool shared: while the export is held, the next write to the cache would
//! otherwise copy the whole pool. One test: MLX memory counters are
//! process-wide.

use ironmlx_lm::core::cache::{KVCache, PagedKvBlockOwner};
use mlx::{Array, Dtype};

const HEADS: i32 = 8;
const DIM: i32 = 128;
const BLOCK: i32 = 128;
/// One K or V page in f32.
const PAGE_BYTES: usize = (HEADS * BLOCK * DIM * 4) as usize;

fn block(value: f32) -> Array {
    let data = vec![value; (HEADS * BLOCK * DIM) as usize];
    (data.as_slice(), (1_i32, HEADS, BLOCK, DIM))
        .try_into()
        .unwrap()
}

#[test]
fn held_block_export_leaves_the_page_pool_unshared() {
    let owner = PagedKvBlockOwner::Request(1);
    let pin = PagedKvBlockOwner::Immutable(100);
    let mut cache = KVCache::new(1, HEADS, DIM, DIM, Dtype::Float32, 8192)
        .with_paged(BLOCK, 64)
        .expect("paged cache");
    cache.bind_paged_execution_rows(&[owner]).expect("bind");
    let first = block(1.0);
    let (k, v) = cache
        .update_and_fetch(&first, &first, &[BLOCK])
        .expect("first block");
    mlx::transforms::eval(&[&k, &v]).expect("eval");
    drop((k, v));
    let handle = cache
        .validate_paged_immutable_block_pin(owner, 0, pin)
        .expect("validate pin")
        .expect("paged");
    assert!(cache.pin_paged_immutable_block_prevalidated(pin, handle));
    let export = cache
        .paged_immutable_block_prefix_on(pin, handle, ())
        .expect("export")
        .expect("paged");
    mlx::transforms::eval(&[&export.k_pages, &export.v_pages]).expect("eval export");
    mlx::transforms::synchronize().expect("synchronize");
    // The pool grows 64 pages at a time, capped at `max_pages` (64): K and V.
    let pool_bytes = 2 * 64 * PAGE_BYTES;

    let before = mlx::memory::snapshot().active_bytes;
    mlx::memory::begin_peak_window();
    let second = block(2.0);
    let (k, v) = cache
        .update_and_fetch(&second, &second, &[BLOCK])
        .expect("second block");
    mlx::transforms::eval(&[&k, &v]).expect("eval");
    mlx::transforms::synchronize().expect("synchronize");
    let growth = mlx::memory::peak_window_bytes().saturating_sub(before);
    // A write in place needs the new block and the fetched K/V (two blocks
    // each); a copy of the pool needs the whole pool again.
    assert!(
        growth < pool_bytes / 2,
        "write grew memory by {growth} bytes with a {pool_bytes}-byte pool"
    );
    assert_eq!(
        export.k_pages.to_vec::<f32>().unwrap(),
        vec![1.0; (HEADS * BLOCK * DIM) as usize]
    );
}
