//! One quota for the server's SSD prefix directory. A larger loaded model
//! can raise the automatic target while its saved prefixes remain reusable.
//! No space is preallocated. Recheck the volume immediately before writes.
use std::{
    path::Path,
    sync::{Arc, Mutex, Weak},
};

use serde::Serialize;

const MIB: usize = 1 << 20;
const GIB: usize = 1 << 30;
const RESERVE: usize = 10 * GIB;

#[derive(Clone, Debug, Default, Serialize)]
pub struct QuotaSnapshot {
    pub automatic: bool,
    pub base_bytes: usize,
    pub effective_bytes: usize,
    pub estimated_bytes: usize,
    pub observed_bytes: usize,
    pub recommended_bytes: usize,
    pub available_bytes: Option<usize>,
    pub last_reason: Option<&'static str>,
}

#[derive(Clone, Debug)]
pub struct DiskQuota(Arc<Mutex<QuotaSnapshot>>);

impl PartialEq for DiskQuota {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for DiskQuota {}

// Health, like prefix persistence counters, is process scoped. Only the
// configuration and live stores own the quota, never the reporter.
static CURRENT: Mutex<Weak<Mutex<QuotaSnapshot>>> = Mutex::new(Weak::new());

pub(super) fn snapshot() -> Option<QuotaSnapshot> {
    let quota = CURRENT.lock().expect("quota registry").upgrade()?;
    let snapshot = quota.lock().expect("disk quota").clone();
    Some(snapshot)
}

fn available(root: &Path) -> Option<usize> {
    super::prefix_save::available_disk(root).map(|(free, _)| free as usize)
}

impl DiskQuota {
    pub fn new(base_bytes: usize, automatic: bool) -> Self {
        Self(Arc::new(Mutex::new(QuotaSnapshot {
            automatic,
            base_bytes,
            effective_bytes: base_bytes,
            ..Default::default()
        })))
    }

    pub(crate) fn plan(&self, root: &Path, bytes: usize) {
        let free = available(root);
        let mut state = self.0.lock().expect("disk quota");
        state.estimated_bytes = state.estimated_bytes.max(bytes);
        state.resolve(free);
        tracing::info!(
            automatic = state.automatic,
            base_bytes = state.base_bytes,
            estimated_bytes = state.estimated_bytes,
            effective_bytes = state.effective_bytes,
            "SSD prefix cache quota planned"
        );
        drop(state);
        *CURRENT.lock().expect("quota registry") = Arc::downgrade(&self.0);
    }

    pub(crate) fn limit(&self) -> usize {
        self.0.lock().expect("disk quota").effective_bytes
    }

    pub(crate) fn fits_artifact(&self, bytes: usize) -> bool {
        let mut state = self.0.lock().expect("disk quota");
        state.observed_bytes = state.observed_bytes.max(bytes);
        let free = state.available_bytes;
        state.resolve(free);
        if bytes > state.effective_bytes {
            state.last_reason = Some("disk_quota");
            return false;
        }
        true
    }

    pub(crate) fn admit(&self, root: &Path, bytes: usize) -> Result<usize, &'static str> {
        self.check(bytes, available(root))
    }

    pub(super) fn check(&self, bytes: usize, free: Option<usize>) -> Result<usize, &'static str> {
        self.check_write(bytes, bytes, free)
    }

    /// Existing shared ranges count toward the retained prefix, but only
    /// new files need free space on the volume during this transaction.
    pub(super) fn admit_segmented(
        &self,
        root: &Path,
        bytes: usize,
        new_bytes: usize,
    ) -> Result<usize, &'static str> {
        self.check_write(bytes, new_bytes, available(root))
    }

    fn check_write(
        &self,
        bytes: usize,
        new_bytes: usize,
        free: Option<usize>,
    ) -> Result<usize, &'static str> {
        let mut state = self.0.lock().expect("disk quota");
        state.observed_bytes = state.observed_bytes.max(bytes);
        let before = state.effective_bytes;
        state.resolve(free);
        if before != state.effective_bytes {
            tracing::info!(
                before,
                effective_bytes = state.effective_bytes,
                bytes,
                "SSD prefix cache quota adjusted"
            );
        }
        let reason = match free {
            None => Some("disk_telemetry"),
            Some(free)
                if free
                    < new_bytes.saturating_add(if state.automatic {
                        RESERVE
                    } else {
                        64 * MIB
                    }) =>
            {
                Some("disk_space")
            }
            _ if bytes.saturating_add(MIB) > state.effective_bytes => Some("disk_quota"),
            _ => None,
        };
        state.last_reason = reason;
        reason.map_or(Ok(state.effective_bytes), Err)
    }
}

impl QuotaSnapshot {
    fn resolve(&mut self, free: Option<usize>) {
        self.available_bytes = free;
        let demand = self.estimated_bytes.max(self.observed_bytes);
        // 20% slack, rounded up to an integral GiB.
        self.recommended_bytes = demand
            .saturating_add(demand.div_ceil(5))
            .div_ceil(GIB)
            .saturating_mul(GIB);
        if !self.automatic {
            return;
        }
        // Mirror ColdCacheCapacityPolicy.maximumGigabytes. Never expand
        // based on an unknown capacity or include temporary file space.
        let Some(free) = free else { return };
        let ceiling = (free / 2).min(free.saturating_sub(RESERVE)).min(100 * GIB);
        self.effective_bytes = self
            .base_bytes
            .max(self.recommended_bytes)
            .min((ceiling / GIB).max(1) * GIB);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_tracks_one_full_prefix_and_keeps_the_largest_observation() {
        let quota = DiskQuota::new(22 * GIB, true);
        let free = Some(220 * GIB);
        assert_eq!(quota.check(26_753_259_270, free), Ok(30 * GIB));
        assert_eq!(quota.check(1024, free), Ok(30 * GIB));
        assert_eq!(quota.check(29 * GIB, free), Ok(35 * GIB));
        assert_eq!(quota.check(90 * GIB, Some(400 * GIB)), Ok(100 * GIB));
        assert_eq!(quota.check(110 * GIB, Some(400 * GIB)), Err("disk_quota"));
    }

    #[test]
    fn full_context_is_planned_before_the_first_write() {
        let mut auto = QuotaSnapshot {
            automatic: true,
            base_bytes: 22 * GIB,
            estimated_bytes: 27_377_696_768,
            ..Default::default()
        };
        auto.resolve(Some(220 * GIB));
        assert_eq!(auto.effective_bytes, 31 * GIB);
        auto.base_bytes = 40 * GIB;
        auto.resolve(Some(400 * GIB));
        assert_eq!(auto.effective_bytes, 40 * GIB);
    }

    #[test]
    fn shared_quota_counts_existing_ranges_without_charging_free_space_twice() {
        let quota = DiskQuota::new(10 * GIB, true);
        let writer = quota.clone();
        assert_eq!(quota.check(GIB, Some(50 * GIB)), Ok(10 * GIB));
        assert!(writer.fits_artifact(20 * GIB));
        assert_eq!(quota.limit(), 24 * GIB);
        assert!(!writer.fits_artifact(26 * GIB));
        assert_eq!(quota.limit(), 25 * GIB);
        // With 17 GiB free the 10 GiB reserve caps retention at 7 GiB.
        assert_eq!(quota.check_write(6 * GIB, GIB, Some(17 * GIB)), Ok(7 * GIB));
        assert_eq!(
            quota.check_write(8 * GIB, GIB, Some(17 * GIB)),
            Err("disk_quota")
        );
        assert_eq!(
            quota.check_write(8 * GIB, 8 * GIB, Some(17 * GIB)),
            Err("disk_space")
        );
    }

    #[test]
    fn manual_and_disk_safety_limits_win_over_estimates() {
        let fixed = DiskQuota::new(22 * GIB, false);
        assert_eq!(
            fixed.check(26_753_259_270, Some(220 * GIB)),
            Err("disk_quota")
        );
        assert_eq!(fixed.limit(), 22 * GIB);
        let auto = DiskQuota::new(22 * GIB, true);
        assert_eq!(
            auto.check(26_753_259_270, Some(44 * GIB)),
            Err("disk_quota")
        );
        assert_eq!(auto.check(9 * GIB, Some(18 * GIB)), Err("disk_space"));
        assert_eq!(auto.limit(), 8 * GIB);
        assert_eq!(auto.check(1, None), Err("disk_telemetry"));
        assert_eq!(auto.check(1, Some(250 * GIB)), Ok(30 * GIB));
    }
}
