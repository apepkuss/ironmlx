//! Request state of a hybrid QSA model: one [`LayerState`] per layer, whole
//! request snapshots and per-forward rollback points. Shared by the hybrid QSA
//! models; nothing here depends on which model is running.
use super::{
    ple_index::PleHistory,
    qsa_state::{QsaRollback, QsaState},
};
use crate::core::cache::{gated_delta::GatedDeltaCacheSnapshot, GatedDeltaCache};
use anyhow::{ensure, Result};
use mlx::{Array, StreamOrDevice};
use std::sync::Arc;

// Kept inline as before the split: boxing the QSA state would add an
// allocation to every request layer and every snapshot.
#[allow(clippy::large_enum_variant)]
pub(crate) enum LayerState {
    Linear {
        gdn: Box<GatedDeltaCache>,
        ple: Option<PleState>,
    },
    Sparse(QsaState),
}
// Inline for the same reason as `LayerState`.
#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
pub(crate) enum LayerSnapshot {
    Linear(GatedDeltaCacheSnapshot, Option<PleState>),
    Sparse(QsaState),
}

pub struct FlashCache {
    pub(crate) layers: Vec<LayerState>,
    pub position: i32,
    pub(crate) cap: i32,
    pub(crate) instance: Arc<()>,
}
#[derive(Clone)]
pub struct FlashCacheSnapshot {
    pub(crate) layers: Vec<LayerSnapshot>,
    pub(crate) position: i32,
    pub(crate) instance: Arc<()>,
}
#[derive(Clone)]
pub struct PleState {
    pub history: PleHistory,
    pub convolution: Option<Array>,
    pub(crate) initial_history: PleHistory,
}
impl PleState {
    pub(crate) fn from_history(history: PleHistory) -> Self {
        Self {
            initial_history: history.clone(),
            history,
            convolution: None,
        }
    }
    pub fn reset(&mut self) {
        self.history = self.initial_history.clone();
        self.convolution = None;
    }
}

impl FlashCache {
    pub fn snapshot(&self) -> FlashCacheSnapshot {
        FlashCacheSnapshot {
            position: self.position,
            instance: Arc::clone(&self.instance),
            layers: self
                .layers
                .iter()
                .map(|state| match state {
                    LayerState::Linear { gdn, ple } => {
                        LayerSnapshot::Linear(gdn.snapshot(), ple.clone())
                    }
                    LayerState::Sparse(state) => LayerSnapshot::Sparse(state.clone()),
                })
                .collect(),
        }
    }
    pub fn restore(&mut self, snapshot: &FlashCacheSnapshot) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.instance, &snapshot.instance)
                && self.layers.len() == snapshot.layers.len(),
            "Flash cache snapshot shape mismatch"
        );
        for (state, snapshot) in self.layers.iter_mut().zip(&snapshot.layers) {
            match (state, snapshot) {
                (LayerState::Linear { gdn, ple }, LayerSnapshot::Linear(base, base_ple)) => {
                    gdn.restore(base)?;
                    *ple = base_ple.clone();
                }
                (LayerState::Sparse(state), LayerSnapshot::Sparse(base)) => *state = base.clone(),
                _ => anyhow::bail!("Flash cache snapshot architecture mismatch"),
            }
        }
        self.position = snapshot.position;
        Ok(())
    }
}

/// What one forward needs to put a [`FlashCache`] back if it fails. Unlike a
/// [`FlashCacheSnapshot`] it holds no QSA history, so the forward can extend
/// the histories in place; it is only valid for that one forward.
pub(crate) struct FlashRollback {
    layers: Vec<LayerRollback>,
    position: i32,
}

// Inline for the same reason as `LayerState`.
#[allow(clippy::large_enum_variant)]
enum LayerRollback {
    Linear(GatedDeltaCacheSnapshot, Option<PleState>),
    Sparse(QsaRollback),
}

impl FlashCache {
    pub(crate) fn rollback_point(&self) -> FlashRollback {
        self.rollback_point_for(false)
    }

    /// Moves every layer's resident prefix back into its histories, as a
    /// forward that only appends would itself. Done before that forward's
    /// rollback point, the point holds no history ([`QsaState::rollback_point_for`])
    /// and the forward's appends run in place.
    pub(crate) fn thaw_resident_on(&mut self, target: StreamOrDevice) -> Result<()> {
        for state in &mut self.layers {
            if let LayerState::Sparse(state) = state {
                state.thaw_resident_on(target)?;
            }
        }
        Ok(())
    }

    /// See [`QsaState::rollback_point_for`].
    pub(crate) fn rollback_point_for(&self, appends_only: bool) -> FlashRollback {
        FlashRollback {
            position: self.position,
            layers: self
                .layers
                .iter()
                .map(|state| match state {
                    LayerState::Linear { gdn, ple } => {
                        LayerRollback::Linear(gdn.snapshot(), ple.clone())
                    }
                    LayerState::Sparse(state) => {
                        LayerRollback::Sparse(state.rollback_point_for(appends_only))
                    }
                })
                .collect(),
        }
    }

    pub(crate) fn roll_back(&mut self, point: &FlashRollback) -> Result<()> {
        ensure!(
            self.layers.len() == point.layers.len(),
            "Flash rollback point shape mismatch"
        );
        for (state, point) in self.layers.iter_mut().zip(&point.layers) {
            match (state, point) {
                (LayerState::Linear { gdn, ple }, LayerRollback::Linear(base, base_ple)) => {
                    gdn.restore(base)?;
                    *ple = base_ple.clone();
                }
                (LayerState::Sparse(state), LayerRollback::Sparse(point)) => {
                    state.roll_back(point)?
                }
                _ => anyhow::bail!("Flash rollback point architecture mismatch"),
            }
        }
        self.position = point.position;
        Ok(())
    }
}
