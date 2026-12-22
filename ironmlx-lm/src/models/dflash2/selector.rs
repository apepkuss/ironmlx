use anyhow::anyhow;
use mlx::{Array, StreamOrDevice};

use crate::core::Loader;
use crate::nn::Linear;
use crate::Result;

use super::DFlash2DraftTree;
use super::{config::DFlash2Config, load_linear};

pub(super) struct DFlash2CandidateSelector {
    predecessor_codebook: Array,
    successor_codebook: Array,
    hidden_projection: Linear,
    top_k: i32,
    vocab_size: i32,
}

impl DFlash2CandidateSelector {
    pub(super) fn projection(&self) -> &Linear {
        &self.hidden_projection
    }

    pub(super) fn from_loader(
        loader: &Loader,
        cfg: &DFlash2Config,
        draft_bits: Option<i32>,
    ) -> Result<Self> {
        Ok(Self {
            predecessor_codebook: loader
                .tensor("candidate_selector.predecessor_codebook")?
                .clone(),
            successor_codebook: loader
                .tensor("candidate_selector.successor_codebook")?
                .clone(),
            hidden_projection: load_linear(
                loader,
                "candidate_selector.hidden_projection",
                draft_bits,
            )?,
            top_k: cfg.dflash_config.selector_top_k,
            vocab_size: cfg.vocab_size,
        })
    }

    #[cfg(test)]
    fn from_components(
        predecessor_codebook: Array,
        successor_codebook: Array,
        hidden_projection: Linear,
        top_k: i32,
        vocab_size: i32,
    ) -> Self {
        Self {
            predecessor_codebook,
            successor_codebook,
            hidden_projection,
            top_k,
            vocab_size,
        }
    }

    /// `logits` cover the full vocabulary, or the tokens `vocab_ids` (a draft
    /// vocabulary) when given.
    pub(super) fn select_greedy_on(
        &self,
        hidden: &Array,
        logits: &Array,
        vocab_ids: Option<&Array>,
        anchor_ids: &Array,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let shape = logits.shape();
        let dims = shape.as_slice();
        let width = match vocab_ids {
            Some(ids) => i32::try_from(ids.size())?,
            None => self.vocab_size,
        };
        if dims.len() != 3 || dims[0] <= 0 || dims[2] != width || width < self.top_k {
            return Err(anyhow!(
                "DFlash2 selector expected logits [B,L,{width}] with B>0, got {dims:?}"
            ));
        }
        let batch = dims[0];
        let length = dims[1];
        let blocks = if native_walk_armed() {
            super::topk::block_candidates(logits, self.top_k, target)?
        } else {
            None
        };
        let candidates = if let Some(indices) = blocks {
            indices
        } else if let Some(indices) = super::topk::candidates(logits, self.top_k, target)? {
            indices
        } else {
            let partition = mlx::ops::sort::argpartition_on(logits, -self.top_k, -1, target)?;
            mlx::ops::indexing::slice_strided_on(
                &partition,
                &[0_i32, 0, width - self.top_k][..],
                &[batch, length, width][..],
                &[1_i32, 1, 1][..],
                target,
            )?
        };
        let unary = mlx::ops::indexing::take_along_axis_on(logits, &candidates, -1, target)?;
        let candidates = match vocab_ids {
            Some(ids) => ids.take_on(&candidates, 0, target)?,
            None => candidates,
        };
        // Keep selector edge scores independent of the number of active rows.
        // This projection is small relative to the target LM head, while its
        // rounding can change the selected draft path and acceptance rate.
        let hidden = {
            let _product_stable_qmm = crate::nn::product_stable_qmm::scope();
            self.hidden_projection.forward_on(hidden, target)?
        };
        if native_walk_armed()
            && candidates.dtype() == mlx::Dtype::Uint32
            && anchor_ids.dtype() == mlx::Dtype::Uint32
            && [
                &unary,
                &hidden,
                &self.predecessor_codebook,
                &self.successor_codebook,
            ]
            .iter()
            .all(|a| a.dtype() == mlx::Dtype::Bfloat16)
        {
            let anchor = anchor_ids.reshape_on((batch,), target)?;
            return Ok(mlx::quantization::dflash2_selector_walk_on(
                &candidates,
                &unary,
                &hidden,
                &anchor,
                &self.predecessor_codebook,
                &self.successor_codebook,
                target,
            )?);
        }
        let mut predecessor = anchor_ids.reshape_on((batch,), target)?;
        let mut path = Vec::with_capacity(length as usize);
        for position in 0..length {
            let candidate_row = mlx::ops::indexing::slice_strided_on(
                &candidates,
                &[0_i32, position, 0][..],
                &[batch, position + 1, self.top_k][..],
                &[1_i32, 1, 1][..],
                target,
            )?
            .reshape_on((batch, self.top_k), target)?;
            let unary_row = mlx::ops::indexing::slice_strided_on(
                &unary,
                &[0_i32, position, 0][..],
                &[batch, position + 1, self.top_k][..],
                &[1_i32, 1, 1][..],
                target,
            )?
            .reshape_on((batch, self.top_k), target)?;
            let hidden_row = mlx::ops::indexing::slice_strided_on(
                &hidden,
                &[0_i32, position, 0][..],
                &[batch, position + 1, hidden.shape().as_slice()[2]][..],
                &[1_i32, 1, 1][..],
                target,
            )?;
            let predecessor_code = self
                .predecessor_codebook
                .take_on(&predecessor, 0, target)?
                .reshape_on((batch, 1, hidden.shape().as_slice()[2]), target)?;
            let successor_code = self.successor_codebook.take_on(&candidate_row, 0, target)?;
            let hidden_row =
                hidden_row.reshape_on((batch, 1, hidden.shape().as_slice()[2]), target)?;
            let edges = mlx::ops::reduction::sum_on(
                &(&(&predecessor_code * &hidden_row) * &successor_code),
                -1_i32,
                false,
                target,
            )?;
            let scores = &unary_row + &edges;
            let selected = mlx::ops::reduction::argmax_on(&scores, -1_i32, false, target)?
                .reshape_on((batch, 1), target)?;
            predecessor =
                mlx::ops::indexing::take_along_axis_on(&candidate_row, &selected, -1, target)?
                    .reshape_on((batch,), target)?;
            path.push(predecessor.clone());
        }
        let refs = path.iter().collect::<Vec<_>>();
        mlx::ops::shape::stack_on(&refs, 1, target).map_err(Into::into)
    }

    /// What the one-dispatch walks read: 16 candidates of each position, the
    /// projected hidden state and the codebooks. `None` for layouts the
    /// kernels do not take.
    fn walk_inputs_on(
        &self,
        hidden: &Array,
        logits: &Array,
        anchor_ids: &Array,
        target: StreamOrDevice,
    ) -> Result<Option<[Array; 2]>> {
        use mlx::Dtype;
        let [batch, _, width] = *logits.shape().as_slice() else {
            return Ok(None);
        };
        let rank = i32::try_from(self.hidden_projection.out_features())?;
        // Logits may cover the first token ids alone.
        if width > self.vocab_size
            || self.top_k != 16
            || rank != 256
            || anchor_ids.dtype() != Dtype::Uint32
            || i32::try_from(anchor_ids.size())? != batch
            || [&self.predecessor_codebook, &self.successor_codebook]
                .iter()
                .any(|a| {
                    a.dtype() != Dtype::Bfloat16 || a.shape().as_slice() != [self.vocab_size, rank]
                })
        {
            return Ok(None);
        }
        let Some(candidates) = super::topk::block_candidates(logits, self.top_k, target)? else {
            return Ok(None);
        };
        let projected = self.hidden_projection.forward_on(hidden, target)?;
        Ok((projected.dtype() == Dtype::Bfloat16).then_some([candidates, projected]))
    }

    /// Up to `nodes` proposals as a tree grown best first on the device:
    /// their tokens (`[1, nodes]`), the row each follows (`[nodes]`, 0 the
    /// anchor and `i + 1` node `i`) and their log-probability after it. Any
    /// leading part of it is a tree of its own. `reserved` is never proposed.
    /// `chances` are the target's `dflash2_tree_chances`. With `draw` a
    /// row's children are draws from its candidates, and the fourth array
    /// (`[nodes, 48]`) holds what [`super::chain::reject_window_on`] reads.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_rows_on(
        &self,
        hidden: &Array,
        logits: &Array,
        anchor_ids: &Array,
        nodes: usize,
        reserved: u32,
        chances: Option<[i32; 4]>,
        draw: Option<super::chain::Draw>,
        target: StreamOrDevice,
    ) -> Result<Option<[Array; 4]>> {
        use mlx::{Dtype, MetalKernel, Shape};
        static KERNEL: std::sync::OnceLock<MetalKernel> = std::sync::OnceLock::new();
        let [1, length, width] = *logits.shape().as_slice() else {
            return Ok(None);
        };
        anyhow::ensure!((1..=32).contains(&nodes), "invalid proposal tree size");
        let Some([candidates, projected]) =
            self.walk_inputs_on(hidden, logits, anchor_ids, target)?
        else {
            return Ok(None);
        };
        if KERNEL.get().is_none() {
            let built = MetalKernel::builder("ironmlx_dflash2_tree_walk")
                .inputs(&[
                    "candidates",
                    "logits",
                    "hidden",
                    "anchor",
                    "pred",
                    "succ",
                    "reserved",
                    "draw",
                ])
                .outputs(&["tokens", "parents", "confidence", "draws"])
                .source(include_str!("tree_walk.metal"))
                .build()?;
            let _ = KERNEL.set(built);
        }
        let reserved = Array::try_from((&[reserved][..], [1]))?;
        let nodes = i32::try_from(nodes)?;
        let seed = draw.map_or([0; 3], |d| {
            [
                d.seed as u32,
                (d.seed >> 32) as u32,
                d.temperature.to_bits(),
            ]
        });
        let seed = Array::try_from((&seed[..], [3]))?;
        let mut out = KERNEL
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[
                &candidates,
                logits,
                &projected,
                anchor_ids,
                &self.predecessor_codebook,
                &self.successor_codebook,
                &reserved,
                &seed,
            ])
            .output_shapes(&[
                Shape::from([1, nodes]),
                Shape::from([nodes]),
                Shape::from([nodes]),
                Shape::from([nodes, 48]),
            ])
            .output_dtypes(&[Dtype::Uint32, Dtype::Int32, Dtype::Float32, Dtype::Uint32])
            .template_int("DRAW", i32::from(draw.is_some()))
            .template_int("L", length)
            .template_int("N", nodes)
            .template_int("V", width)
            .template_int("CHANCE", i32::from(chances.is_some()))
            .template_int("A1", chances.map_or(0, |c| c[0]))
            .template_int("B1", chances.map_or(0, |c| c[1]))
            .template_int("A2", chances.map_or(0, |c| c[2]))
            .template_int("B2", chances.map_or(0, |c| c[3]))
            .grid(512, 1, 1)
            .threadgroup(512, 1, 1)
            .stream(target)
            .dispatch()?;
        Ok(Some([
            out.take_at(0)?,
            out.take_at(0)?,
            out.take_at(0)?,
            out.take_at(0)?,
        ]))
    }

    /// [`Self::select_greedy_on`] in two small dispatches over the full
    /// vocabulary, with the log-probability of each chosen token among its
    /// position's candidates given the one before it. `None` for layouts the
    /// kernels do not take.
    pub(super) fn select_path_on(
        &self,
        hidden: &Array,
        logits: &Array,
        anchor_ids: &Array,
        target: StreamOrDevice,
    ) -> Result<Option<(Array, Array)>> {
        use mlx::{Dtype, MetalKernel, Shape};
        static KERNEL: std::sync::OnceLock<MetalKernel> = std::sync::OnceLock::new();
        let [batch, length, width] = *logits.shape().as_slice() else {
            return Ok(None);
        };
        let Some([candidates, projected]) =
            self.walk_inputs_on(hidden, logits, anchor_ids, target)?
        else {
            return Ok(None);
        };
        if KERNEL.get().is_none() {
            let built = MetalKernel::builder("ironmlx_dflash2_path_walk")
                .inputs(&["candidates", "logits", "hidden", "anchor", "pred", "succ"])
                .outputs(&["tokens", "confidence"])
                .source(include_str!("path_walk.metal"))
                .build()?;
            let _ = KERNEL.set(built);
        }
        let mut out = KERNEL
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[
                &candidates,
                logits,
                &projected,
                anchor_ids,
                &self.predecessor_codebook,
                &self.successor_codebook,
            ])
            .output_shapes(&[Shape::from([batch, length]), Shape::from([batch, length])])
            .output_dtypes(&[Dtype::Uint32, Dtype::Float32])
            .template_int("L", length)
            .template_int("V", width)
            .grid(512 * batch, 1, 1)
            .threadgroup(512, 1, 1)
            .stream(target)
            .dispatch()?;
        Ok(Some((out.take_at(0)?, out.take_at(0)?)))
    }

    /// Build a bounded best-first tree from one proposal lattice. Candidate
    /// extraction and codebook gathers stay on the device; only the compact
    /// `[depth, top_k, rank]` lattice is materialized for the fifteen-node
    /// host priority walk.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_tree_on(
        &self,
        before_readback: &mut dyn FnMut() -> Result<()>,
        hidden: &Array,
        logits: &Array,
        vocab_ids: Option<&Array>,
        anchor_ids: &Array,
        max_nodes: usize,
        children_per_node: usize,
        target: StreamOrDevice,
    ) -> Result<DFlash2DraftTree> {
        anyhow::ensure!(
            (1..=DFlash2DraftTree::MAX_NODES).contains(&max_nodes),
            "DFlash2 tree max_nodes must be in [1, {}]",
            DFlash2DraftTree::MAX_NODES
        );
        anyhow::ensure!(
            children_per_node > 0,
            "DFlash2 tree children_per_node must be positive"
        );
        let shape = logits.shape();
        let dims = shape.as_slice();
        let width = match vocab_ids {
            Some(ids) => i32::try_from(ids.size())?,
            None => self.vocab_size,
        };
        anyhow::ensure!(
            dims.len() == 3
                && dims[0] == 1
                && dims[1] > 0
                && dims[2] == width
                && width >= self.top_k,
            "DFlash2 tree selector expected logits [1,L,{width}], got {dims:?}"
        );
        let depth = dims[1] as usize;
        let rank = self.hidden_projection.out_features();
        let candidates = if let Some(indices) = super::topk::candidates(logits, self.top_k, target)?
        {
            indices
        } else {
            let partition = mlx::ops::sort::argpartition_on(logits, -self.top_k, -1, target)?;
            mlx::ops::indexing::slice_strided_on(
                &partition,
                &[0_i32, 0, width - self.top_k][..],
                &[1_i32, dims[1], width][..],
                &[1_i32, 1, 1][..],
                target,
            )?
        };
        let unary = mlx::ops::indexing::take_along_axis_on(logits, &candidates, -1, target)?;
        let candidates = match vocab_ids {
            Some(ids) => ids.take_on(&candidates, 0, target)?,
            None => candidates,
        };
        let projected = {
            let _product_stable_qmm = crate::nn::product_stable_qmm::scope();
            self.hidden_projection.forward_on(hidden, target)?
        };
        let flat_candidates = candidates.reshape_on((-1_i32,), target)?;
        let predecessor = self
            .predecessor_codebook
            .take_on(&flat_candidates, 0, target)?;
        let successor = self
            .successor_codebook
            .take_on(&flat_candidates, 0, target)?;
        let anchor = anchor_ids.reshape_on((-1_i32,), target)?;
        let anchor_predecessor = self.predecessor_codebook.take_on(&anchor, 0, target)?;
        // Queue all host-transfer casts before one evaluation boundary. The
        // previous per-field cast/to_vec sequence launched up to five tiny
        // GPU jobs after the lattice had already finished.
        let unary = mlx::ops::cast::astype_on(&unary, mlx::Dtype::Float32, target)?;
        let projected = mlx::ops::cast::astype_on(&projected, mlx::Dtype::Float32, target)?;
        let predecessor = mlx::ops::cast::astype_on(&predecessor, mlx::Dtype::Float32, target)?;
        let successor = mlx::ops::cast::astype_on(&successor, mlx::Dtype::Float32, target)?;
        let anchor_predecessor =
            mlx::ops::cast::astype_on(&anchor_predecessor, mlx::Dtype::Float32, target)?;
        let arrays = [
            &candidates,
            &unary,
            &projected,
            &predecessor,
            &successor,
            &anchor_predecessor,
        ];
        // Submit the lattice, let the caller queue work behind it, then read
        // it back (waits for the lattice only).
        mlx::transforms::async_eval(&arrays)?;
        before_readback()?;

        let lattice = HostDraftLattice {
            depth,
            width: self.top_k as usize,
            rank,
            candidates: candidates.to_vec::<u32>()?,
            unary: unary.to_vec::<f32>()?,
            projected: projected.to_vec::<f32>()?,
            predecessor: predecessor.to_vec::<f32>()?,
            successor: successor.to_vec::<f32>()?,
            anchor_predecessor: anchor_predecessor.to_vec::<f32>()?,
        };
        lattice.best_first_tree(max_nodes, children_per_node.min(lattice.width))
    }
}

struct HostDraftLattice {
    depth: usize,
    width: usize,
    rank: usize,
    candidates: Vec<u32>,
    unary: Vec<f32>,
    projected: Vec<f32>,
    predecessor: Vec<f32>,
    successor: Vec<f32>,
    anchor_predecessor: Vec<f32>,
}

#[derive(Clone, Copy)]
struct FrontierNode {
    score: f64,
    parent: i32,
    token: u32,
    depth: usize,
    candidate: usize,
}

impl HostDraftLattice {
    fn vector<'a>(&self, values: &'a [f32], depth: usize, candidate: usize) -> &'a [f32] {
        let start = (depth * self.width + candidate) * self.rank;
        &values[start..start + self.rank]
    }

    fn child_scores(&self, predecessor: &[f32], depth: usize) -> Vec<f64> {
        let hidden = &self.projected[depth * self.rank..(depth + 1) * self.rank];
        let mut scores = (0..self.width)
            .map(|candidate| {
                let successor = self.vector(&self.successor, depth, candidate);
                let edge = predecessor
                    .iter()
                    .zip(hidden)
                    .zip(successor)
                    .map(|((&p, &h), &s)| f64::from(p) * f64::from(h) * f64::from(s))
                    .sum::<f64>();
                let unary = f64::from(self.unary[depth * self.width + candidate]);
                if super::experimental_tree_profile() {
                    (unary + 0.6 * edge) / 1.5
                } else {
                    unary + edge
                }
            })
            .collect::<Vec<_>>();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let normalizer = scores
            .iter()
            .map(|score| (*score - max).exp())
            .sum::<f64>()
            .ln()
            + max;
        for score in &mut scores {
            *score -= normalizer;
        }
        scores
    }

    fn push_children(
        &self,
        frontier: &mut Vec<FrontierNode>,
        predecessor: &[f32],
        depth: usize,
        parent: i32,
        parent_score: f64,
        children: usize,
    ) {
        let scores = self.child_scores(predecessor, depth);
        let mut order = (0..self.width).collect::<Vec<_>>();
        order.sort_by(|&left, &right| {
            scores[right].total_cmp(&scores[left]).then_with(|| {
                self.candidates[depth * self.width + left]
                    .cmp(&self.candidates[depth * self.width + right])
            })
        });
        for candidate in order.into_iter().take(children) {
            frontier.push(FrontierNode {
                score: parent_score + scores[candidate],
                parent,
                token: self.candidates[depth * self.width + candidate],
                depth,
                candidate,
            });
        }
    }

    fn best_first_tree(&self, max_nodes: usize, children: usize) -> Result<DFlash2DraftTree> {
        anyhow::ensure!(
            self.depth > 0 && self.width > 0 && self.rank > 0,
            "empty DFlash2 lattice"
        );
        let mut frontier = Vec::new();
        self.push_children(
            &mut frontier,
            &self.anchor_predecessor,
            0,
            -1,
            0.0,
            children,
        );
        let mut tokens = Vec::with_capacity(max_nodes);
        let mut parents = Vec::with_capacity(max_nodes);
        while !frontier.is_empty() && tokens.len() < max_nodes {
            let next = frontier
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| {
                    left.score
                        .total_cmp(&right.score)
                        .then_with(|| right.token.cmp(&left.token))
                })
                .map(|(index, _)| index)
                .expect("non-empty frontier");
            let node = frontier.swap_remove(next);
            let node_index = i32::try_from(tokens.len())?;
            tokens.push(node.token);
            parents.push(node.parent);
            if node.depth + 1 < self.depth {
                let predecessor = self.vector(&self.predecessor, node.depth, node.candidate);
                self.push_children(
                    &mut frontier,
                    predecessor,
                    node.depth + 1,
                    node_index,
                    node.score,
                    children,
                );
            }
        }
        DFlash2DraftTree::new(tokens, parents)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    fn best_first_tree_is_bounded_deterministic_and_topological() {
        let lattice = HostDraftLattice {
            depth: 3,
            width: 2,
            rank: 1,
            candidates: vec![10, 11, 20, 21, 30, 31],
            unary: vec![2.0, 1.0, 2.0, 1.0, 2.0, 1.0],
            projected: vec![1.0; 3],
            predecessor: vec![1.0; 6],
            successor: vec![0.0; 6],
            anchor_predecessor: vec![1.0],
        };
        let first = lattice.best_first_tree(7, 2).expect("first tree");
        let second = lattice.best_first_tree(7, 2).expect("second tree");
        assert_eq!(first, second);
        assert_eq!(first.tokens.len(), 7);
        assert!(first
            .parents
            .iter()
            .enumerate()
            .all(|(node, parent)| *parent == -1 || (*parent as usize) < node));
        assert!(first.leaf_paths().len() <= 4);
        assert!(first.depths().into_iter().all(|depth| depth <= 3));
    }

    /// The device grows the host's best-first tree.
    #[test]
    #[serial(mlx_metal)]
    fn device_tree_matches_the_host_tree() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        const V: i32 = 4096;
        let noise = |shape: &[i32], seed: u64, scale: f32| -> Result<Array> {
            let x = mlx::random::normal()
                .shape(shape)
                .key(&mlx::random::key(seed)?)
                .sample()?;
            let scale = Array::try_from((&[scale][..], ()))?;
            Ok((&x * &scale).astype(mlx::Dtype::Bfloat16)?)
        };
        let t = StreamOrDevice::default();
        for round in 0..12 {
            let selector = DFlash2CandidateSelector::from_components(
                noise(&[V, 256], round * 7 + 1, 0.4)?,
                noise(&[V, 256], round * 7 + 2, 0.4)?,
                Linear::new_fp(noise(&[256, 64], round * 7 + 3, 0.1)?, None),
                16,
                V,
            );
            let hidden = noise(&[1, 7, 64], round * 7 + 4, 1.0)?;
            let logits = noise(&[1, 7, V], round * 7 + 5, 2.0)?;
            let anchor = Array::try_from((&[17_u32][..], [1, 1]))?;
            let host = selector.select_tree_on(
                &mut || Ok(()),
                &hidden,
                &logits,
                None,
                &anchor,
                7,
                16,
                t,
            )?;
            let [tokens, parents, confidence, _] = selector
                .select_rows_on(&hidden, &logits, &anchor, 7, V as u32, None, None, t)?
                .expect("walk kernels");
            // The device rounds scores to BF16, so near-equal nodes may swap.
            let paths = |tokens: &[u32], rows: &[i32]| {
                let mut paths: Vec<Vec<u32>> = Vec::new();
                for (token, &row) in tokens.iter().zip(rows) {
                    let mut path = match usize::try_from(row) {
                        Ok(row) if row > 0 => paths[row - 1].clone(),
                        _ => Vec::new(),
                    };
                    path.push(*token);
                    paths.push(path);
                }
                paths
            };
            let rows: Vec<i32> = host.parents.iter().map(|p| p + 1).collect();
            let host_paths = paths(&host.tokens, &rows);
            let parents = parents.to_vec::<i32>()?;
            assert!(parents.iter().zip(0..).all(|(&row, node)| row <= node));
            let shared = paths(&tokens.to_vec::<u32>()?, &parents)
                .iter()
                .filter(|path| host_paths.contains(path))
                .count();
            assert!(shared >= 6, "round {round}: {shared} of 7 paths shared");
            assert!(confidence.to_vec::<f32>()?.iter().all(|c| *c <= 0.0));
            // A reserved token is never proposed, the others move up.
            let reserved = host.tokens[0];
            let [tokens, ..] = selector
                .select_rows_on(&hidden, &logits, &anchor, 7, reserved, None, None, t)?
                .expect("walk kernels");
            assert!(!tokens.to_vec::<u32>()?.contains(&reserved));
        }
        Ok(())
    }

    /// A drawn tree's children are their rows' draws in the order drawn, the
    /// first of them following the candidates' probabilities.
    #[test]
    #[serial(mlx_metal)]
    fn drawn_tree_takes_each_row_draws_in_order() -> Result<()> {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
        }
        const V: i32 = 4096;
        const TRIALS: u64 = 3000;
        let noise = |shape: &[i32], seed: u64, scale: f32| -> Result<Array> {
            let x = mlx::random::normal()
                .shape(shape)
                .key(&mlx::random::key(seed)?)
                .sample()?;
            let scale = Array::try_from((&[scale][..], ()))?;
            Ok((&x * &scale).astype(mlx::Dtype::Bfloat16)?)
        };
        let t = StreamOrDevice::default();
        let selector = DFlash2CandidateSelector::from_components(
            noise(&[V, 256], 1, 0.4)?,
            noise(&[V, 256], 2, 0.4)?,
            Linear::new_fp(noise(&[256, 64], 3, 0.1)?, None),
            16,
            V,
        );
        let hidden = noise(&[1, 7, 64], 4, 1.0)?;
        let logits = noise(&[1, 7, V], 5, 1.0)?;
        let anchor = Array::try_from((&[17_u32][..], [1, 1]))?;
        let mut firsts = std::collections::HashMap::<u32, u64>::new();
        let mut odds = Vec::new();
        for seed in 0..TRIALS {
            let draw = super::super::chain::Draw {
                seed: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15),
                temperature: 1.0,
            };
            let [tokens, parents, _, draws] = selector
                .select_rows_on(&hidden, &logits, &anchor, 7, V as u32, None, Some(draw), t)?
                .expect("walk kernels");
            let (tokens, parents) = (tokens.to_vec::<u32>()?, parents.to_vec::<i32>()?);
            let draws = draws.to_vec::<u32>()?;
            for row in 0..7 {
                let mine = &draws[row * 48..row * 48 + 48];
                // The row's children, in node order, are its draws 0, 1, ..
                let children: Vec<u32> = (0..7)
                    .filter(|&node| parents[node] == row as i32)
                    .map(|node| tokens[node])
                    .collect();
                for (turn, child) in children.iter().enumerate() {
                    let at = (0..16).find(|&i| mine[32 + i] == turn as u32);
                    assert_eq!(at.map(|i| mine[i]), Some(*child), "seed {seed} row {row}");
                }
                // One more draw was looked at, and no others.
                let shown = (0..16).filter(|&i| mine[32 + i] != 255).count();
                assert_eq!(shown, children.len() + 1, "seed {seed} row {row}");
                let total: f32 = (0..16).map(|i| f32::from_bits(mine[16 + i])).sum();
                assert!((total - 1.0).abs() < 1e-3, "seed {seed} row {row}: {total}");
            }
            let first = (0..16).find(|&i| draws[32 + i] == 0).expect("a first draw");
            *firsts.entry(draws[first]).or_default() += 1;
            if seed == 0 {
                odds = (0..16)
                    .map(|i| (draws[i], f64::from(f32::from_bits(draws[16 + i]))))
                    .collect();
            }
        }
        for (token, chance) in odds {
            let seen = firsts.get(&token).copied().unwrap_or(0) as f64 / TRIALS as f64;
            let slack = 5.0 * (chance * (1.0 - chance) / TRIALS as f64).sqrt() + 2e-3;
            assert!(
                (seen - chance).abs() < slack,
                "token {token} drawn first {seen:.4}, wants {chance:.4}"
            );
        }
        Ok(())
    }

    #[test]
    #[serial(mlx_metal)]
    fn selector_walk_uses_predecessor_dependent_edges() {
        let predecessor: Array = (
            &[1.0_f32, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.0][..],
            &[4_i32, 2][..],
        )
            .try_into()
            .expect("predecessor");
        let successor: Array = (
            &[0.0_f32, 0.0, 2.0, 0.0, 0.0, 2.0, -2.0, 0.0][..],
            &[4_i32, 2][..],
        )
            .try_into()
            .expect("successor");
        let selector = DFlash2CandidateSelector::from_components(
            predecessor,
            successor,
            Linear::new_fp(
                (&[1.0_f32, 0.0, 0.0, 1.0][..], &[2_i32, 2][..])
                    .try_into()
                    .expect("identity"),
                None,
            ),
            2,
            4,
        );
        let hidden: Array = (&[1.0_f32, 0.0, 0.0, 1.0][..], &[1_i32, 2, 2][..])
            .try_into()
            .expect("hidden");
        let logits: Array = (
            &[0.0_f32, 1.0, 0.9, -1.0, 0.0, -1.0, 1.0, 0.9][..],
            &[1_i32, 2, 4][..],
        )
            .try_into()
            .expect("logits");
        let anchor: Array = (&[0_u32][..], &[1_i32][..]).try_into().expect("anchor");
        let selected = selector
            .select_greedy_on(&hidden, &logits, None, &anchor, StreamOrDevice::default())
            .expect("select")
            .to_vec::<u32>()
            .expect("tokens");
        assert_eq!(selected, vec![1, 2]);
    }

    #[test]
    #[serial(mlx_metal)]
    fn selector_walk_keeps_batch_rows_isolated() {
        let predecessor: Array = (
            &[1.0_f32, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.0][..],
            &[4_i32, 2][..],
        )
            .try_into()
            .expect("predecessor");
        let successor: Array = (
            &[0.0_f32, 0.0, 2.0, 0.0, 0.0, 2.0, -2.0, 0.0][..],
            &[4_i32, 2][..],
        )
            .try_into()
            .expect("successor");
        let selector = DFlash2CandidateSelector::from_components(
            predecessor,
            successor,
            Linear::new_fp(
                (&[1.0_f32, 0.0, 0.0, 1.0][..], &[2_i32, 2][..])
                    .try_into()
                    .expect("identity"),
                None,
            ),
            2,
            4,
        );
        let hidden: Array = (
            &[1.0_f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0][..],
            &[2_i32, 2, 2][..],
        )
            .try_into()
            .expect("hidden");
        let logits: Array = (
            &[
                0.0_f32, 1.0, 0.9, -1.0, 0.0, -1.0, 1.0, 0.9, 0.0, 1.0, 0.9, -1.0, 0.0, -1.0, 1.0,
                0.9,
            ][..],
            &[2_i32, 2, 4][..],
        )
            .try_into()
            .expect("logits");
        let anchor: Array = (&[0_u32, 0][..], &[2_i32][..]).try_into().expect("anchor");
        let selected = selector
            .select_greedy_on(&hidden, &logits, None, &anchor, StreamOrDevice::default())
            .expect("select")
            .to_vec::<u32>()
            .expect("tokens");
        assert_eq!(selected, vec![1, 2, 1, 2]);
    }
}

thread_local! {
    static NATIVE_WALK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(super) struct NativeWalkScope;

impl Drop for NativeWalkScope {
    fn drop(&mut self) {
        NATIVE_WALK.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

/// Greedy walks in this scope run as one native dispatch
/// (`mlx::quantization::dflash2_selector_walk_on`) instead of one op chain
/// per position. Its edge scores sum the BF16 products in float (lane-strided,
/// then SIMD-reduced), so a path can differ from the op chain's in a near tie;
/// the selection only proposes drafts, and verification decides every token.
pub(super) fn native_walk_scope() -> NativeWalkScope {
    NATIVE_WALK.with(|depth| depth.set(depth.get().saturating_add(1)));
    NativeWalkScope
}

fn native_walk_armed() -> bool {
    NATIVE_WALK.with(|depth| depth.get() > 0)
}
