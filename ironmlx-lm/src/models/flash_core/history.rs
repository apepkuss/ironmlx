//! Append-only QSA history kept in a buffer with spare rows, so that a
//! single decode token is written in place instead of copying the whole
//! history into a new array.
//!
//! The buffer is an ordinary MLX array and every write goes through MLX
//! value semantics: a write to a buffer that a snapshot still references
//! copies it, so clones never observe each other's appends. Rows at and past
//! `len` are unspecified and are never read.
use anyhow::{ensure, Result};
use mlx::ops::{indexing::slice_update_on, shape::concatenate_on};
use mlx::{Array, StreamOrDevice};

/// Rows a single-token append reserves ahead, so the next ones need no copy.
const STEP: i32 = 1024;

#[derive(Clone)]
pub struct History {
    buffer: Array,
    axis: usize,
    len: i32,
}

impl History {
    /// A history holding exactly `array`, whose `axis` counts positions.
    pub fn exact(array: Array, axis: usize) -> Result<Self> {
        let len = *array
            .shape()
            .as_slice()
            .get(axis)
            .ok_or_else(|| anyhow::anyhow!("history axis out of range"))?;
        Ok(Self {
            buffer: array,
            axis,
            len,
        })
    }

    pub fn len(&self) -> i32 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The storage itself, including any spare rows.
    pub fn buffer(&self) -> &Array {
        &self.buffer
    }

    fn capacity(&self) -> i32 {
        self.buffer.shape().as_slice()[self.axis]
    }

    fn bounds(&self, from: i32, to: i32) -> (Vec<i32>, Vec<i32>) {
        let shape = self.buffer.shape();
        let mut start = vec![0; shape.as_slice().len()];
        let mut stop = shape.as_slice().to_vec();
        start[self.axis] = from;
        stop[self.axis] = to;
        (start, stop)
    }

    /// Positions `[0, len)` without copying. With spare rows this is a strided
    /// view; pass it only to operations that honor strides.
    pub fn view_on(&self, target: StreamOrDevice) -> Result<Array> {
        if self.len == self.capacity() {
            return Ok(self.buffer.clone());
        }
        let (start, stop) = self.bounds(0, self.len);
        Ok(self
            .buffer
            .slice_on(start.as_slice(), stop.as_slice(), target)?)
    }

    /// Positions `[0, len)` as a row-contiguous array of exactly that length.
    pub fn exact_on(&self, target: StreamOrDevice) -> Result<Array> {
        if self.len == self.capacity() {
            return Ok(self.buffer.clone());
        }
        Ok(self.view_on(target)?.contiguous_on(false, target)?)
    }

    /// Appends `new` along the axis. A single position is written into spare
    /// rows, reserving up to `limit` positions when there are none left. A
    /// longer run is concatenated into an exact array, as prefill needs.
    pub fn append_on(&mut self, new: &Array, limit: i32, target: StreamOrDevice) -> Result<()> {
        let new_shape = new.shape();
        let added = *new_shape
            .as_slice()
            .get(self.axis)
            .ok_or_else(|| anyhow::anyhow!("history append rank mismatch"))?;
        ensure!(added > 0, "history append is empty");
        let end = self
            .len
            .checked_add(added)
            .ok_or_else(|| anyhow::anyhow!("history length overflow"))?;
        self.buffer = if added > 1 {
            concatenate_on(&[&self.view_on(target)?, new], self.axis as i32, target)?
        } else if end <= self.capacity() {
            let (start, stop) = self.bounds(self.len, end);
            let strides = vec![1; start.len()];
            slice_update_on(
                &self.buffer,
                new,
                start.as_slice(),
                stop.as_slice(),
                strides.as_slice(),
                target,
            )?
        } else {
            let capacity = (end.saturating_add(STEP - 1) / STEP * STEP)
                .min(limit)
                .max(end);
            let view = self.view_on(target)?;
            if capacity == end {
                concatenate_on(&[&view, new], self.axis as i32, target)?
            } else {
                let mut spare = new_shape.as_slice().to_vec();
                spare[self.axis] = capacity - end;
                let spare = Array::zeros_on(spare.as_slice(), new.dtype(), target)?;
                concatenate_on(&[&view, new, &spare], self.axis as i32, target)?
            }
        };
        self.len = end;
        Ok(())
    }

    /// Appends `new` along the axis into spare rows, as a single-token
    /// append does, whatever its length. Without room it reserves an eighth
    /// of the new length ahead (rounded up to whole steps, up to `limit`), so
    /// a long prefill copies its history a logarithmic number of times
    /// instead of at every chunk. Readers get a strided [`Self::view_on`] or
    /// the [`Self::buffer`] itself.
    pub fn append_reserving_on(
        &mut self,
        new: &Array,
        limit: i32,
        target: StreamOrDevice,
    ) -> Result<()> {
        let new_shape = new.shape();
        let added = *new_shape
            .as_slice()
            .get(self.axis)
            .ok_or_else(|| anyhow::anyhow!("history append rank mismatch"))?;
        ensure!(added > 0, "history append is empty");
        let end = self
            .len
            .checked_add(added)
            .ok_or_else(|| anyhow::anyhow!("history length overflow"))?;
        self.buffer = if end <= self.capacity() {
            let (start, stop) = self.bounds(self.len, end);
            let strides = vec![1; start.len()];
            slice_update_on(
                &self.buffer,
                new,
                start.as_slice(),
                stop.as_slice(),
                strides.as_slice(),
                target,
            )?
        } else {
            let capacity = (end.saturating_add(end / 8).saturating_add(STEP - 1) / STEP * STEP)
                .min(limit)
                .max(end);
            let view = self.view_on(target)?;
            if capacity == end {
                concatenate_on(&[&view, new], self.axis as i32, target)?
            } else {
                let mut spare = new_shape.as_slice().to_vec();
                spare[self.axis] = capacity - end;
                let spare = Array::zeros_on(spare.as_slice(), new.dtype(), target)?;
                concatenate_on(&[&view, new, &spare], self.axis as i32, target)?
            }
        };
        self.len = end;
        Ok(())
    }

    /// Drops positions at and past `len`.
    pub fn truncate(&mut self, len: i32) -> Result<()> {
        ensure!((0..=self.len).contains(&len), "invalid history truncation");
        self.len = len;
        Ok(())
    }

    /// Puts back the history as it was at length `len`, before the one
    /// append made since. The caller kept no handle of the earlier buffer,
    /// which is what lets the append run in place.
    ///
    /// If that append is still an unevaluated graph node, the buffer it was
    /// applied to is taken back from the node, so nothing of the abandoned
    /// forward stays referenced. If it was evaluated, positions below `len`
    /// are unchanged and only the length is reset.
    pub fn undo_append(&mut self, len: i32) -> Result<()> {
        ensure!((0..=self.len).contains(&len), "invalid history rollback");
        if self.len > len {
            if let Some(before) = self.buffer.pending_first_input() {
                self.buffer = before;
            }
        }
        ensure!(
            self.buffer.shape().as_slice().get(self.axis) >= Some(&len),
            "history rollback lost positions"
        );
        self.len = len;
        Ok(())
    }
}

/// Appends to `history`, starting it with `new` when there is none.
pub fn append_on(
    history: &mut Option<History>,
    new: &Array,
    axis: usize,
    limit: i32,
    target: StreamOrDevice,
) -> Result<()> {
    match history {
        Some(history) => history.append_on(new, limit, target),
        None => {
            *history = Some(History::exact(new.clone(), axis)?);
            Ok(())
        }
    }
}

/// [`History::append_reserving_on`], starting the history with `new` when
/// there is none.
pub fn append_reserving_on(
    history: &mut Option<History>,
    new: &Array,
    axis: usize,
    limit: i32,
    target: StreamOrDevice,
) -> Result<()> {
    match history {
        Some(history) => history.append_reserving_on(new, limit, target),
        None => {
            *history = Some(History::exact(new.clone(), axis)?);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx::Dtype;

    fn rows(values: &[f32]) -> Array {
        Array::try_from((values, [1, values.len() as i32, 1])).unwrap()
    }

    fn read(history: &History) -> Vec<f32> {
        history
            .exact_on(().into())
            .unwrap()
            .astype(Dtype::Float32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn single_appends_reserve_rows_and_keep_values() {
        let target = StreamOrDevice::default();
        let mut history = History::exact(rows(&[1.0, 2.0]), 1).unwrap();
        history.append_on(&rows(&[3.0]), 4096, target).unwrap();
        assert_eq!(history.buffer().shape().as_slice(), [1, STEP, 1]);
        history.append_on(&rows(&[4.0]), 4096, target).unwrap();
        assert_eq!(history.buffer().shape().as_slice(), [1, STEP, 1]);
        assert_eq!(history.len(), 4);
        assert_eq!(read(&history), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            history.view_on(target).unwrap().shape().as_slice(),
            [1, 4, 1]
        );
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn reservation_stays_within_the_limit() {
        let target = StreamOrDevice::default();
        let mut history = History::exact(rows(&[1.0, 2.0]), 1).unwrap();
        history.append_on(&rows(&[3.0]), 5, target).unwrap();
        assert_eq!(history.buffer().shape().as_slice(), [1, 5, 1]);
        history.append_on(&rows(&[4.0]), 3, target).unwrap();
        history.append_on(&rows(&[5.0]), 3, target).unwrap();
        history.append_on(&rows(&[6.0]), 3, target).unwrap();
        assert_eq!(history.buffer().shape().as_slice(), [1, 6, 1]);
        assert_eq!(read(&history), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn longer_appends_stay_exact() {
        let target = StreamOrDevice::default();
        let mut history = History::exact(rows(&[1.0]), 1).unwrap();
        history.append_on(&rows(&[2.0]), 4096, target).unwrap();
        history.append_on(&rows(&[3.0, 4.0]), 4096, target).unwrap();
        assert_eq!(history.buffer().shape().as_slice(), [1, 4, 1]);
        assert_eq!(read(&history), [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn reserving_appends_write_runs_into_spare_rows() {
        let target = StreamOrDevice::default();
        let mut history = History::exact(rows(&[1.0, 2.0]), 1).unwrap();
        history
            .append_reserving_on(&rows(&[3.0, 4.0]), 4096, target)
            .unwrap();
        assert_eq!(history.buffer().shape().as_slice(), [1, STEP, 1]);
        history
            .append_reserving_on(&rows(&[5.0, 6.0, 7.0]), 4096, target)
            .unwrap();
        assert_eq!(history.buffer().shape().as_slice(), [1, STEP, 1]);
        assert_eq!(read(&history), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let run: Vec<f32> = (0..2000).map(|i| i as f32).collect();
        history
            .append_reserving_on(&rows(&run), 2100, target)
            .unwrap();
        assert_eq!(history.buffer().shape().as_slice(), [1, 2100, 1]);
        assert_eq!(history.len(), 2007);
        assert_eq!(read(&history)[7..], run[..]);
        history.undo_append(7).unwrap();
        assert_eq!(read(&history), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn clones_do_not_see_later_appends() {
        let target = StreamOrDevice::default();
        let mut history = History::exact(rows(&[1.0]), 1).unwrap();
        history.append_on(&rows(&[2.0]), 4096, target).unwrap();
        history.buffer().eval().unwrap();
        let snapshot = history.clone();
        history.append_on(&rows(&[3.0]), 4096, target).unwrap();
        let mut fork = snapshot.clone();
        fork.append_on(&rows(&[9.0]), 4096, target).unwrap();
        assert_eq!(read(&history), [1.0, 2.0, 3.0]);
        assert_eq!(read(&fork), [1.0, 2.0, 9.0]);
        assert_eq!(read(&snapshot), [1.0, 2.0]);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn truncated_rows_are_overwritten() {
        let target = StreamOrDevice::default();
        let mut history = History::exact(rows(&[1.0]), 1).unwrap();
        for value in [2.0, 3.0, 4.0] {
            history.append_on(&rows(&[value]), 4096, target).unwrap();
        }
        history.truncate(2).unwrap();
        history.append_on(&rows(&[7.0]), 4096, target).unwrap();
        assert_eq!(read(&history), [1.0, 2.0, 7.0]);
        assert!(history.truncate(4).is_err());
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn undo_takes_back_the_buffer_of_a_pending_append() {
        let target = StreamOrDevice::default();
        let mut history = History::exact(rows(&[1.0]), 1).unwrap();
        history.append_on(&rows(&[2.0]), 4096, target).unwrap();
        history.buffer().eval().unwrap();
        // In place and still pending: the earlier buffer comes back.
        history.append_on(&rows(&[3.0]), 4096, target).unwrap();
        assert!(history.buffer().pending_first_input().is_some());
        history.undo_append(2).unwrap();
        assert!(history.buffer().pending_first_input().is_none());
        assert_eq!(read(&history), [1.0, 2.0]);
        // Growing and still pending.
        let mut exact = History::exact(rows(&[1.0, 2.0]), 1).unwrap();
        exact.buffer().eval().unwrap();
        exact.append_on(&rows(&[3.0]), 4096, target).unwrap();
        exact.undo_append(2).unwrap();
        assert_eq!(exact.buffer().shape().as_slice(), [1, 2, 1]);
        assert_eq!(read(&exact), [1.0, 2.0]);
        // A longer run.
        exact.append_on(&rows(&[3.0, 4.0]), 4096, target).unwrap();
        exact.undo_append(2).unwrap();
        assert_eq!(read(&exact), [1.0, 2.0]);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn undo_keeps_an_evaluated_append_and_resets_the_length() {
        let target = StreamOrDevice::default();
        let mut history = History::exact(rows(&[1.0]), 1).unwrap();
        history.append_on(&rows(&[2.0]), 4096, target).unwrap();
        history.append_on(&rows(&[3.0]), 4096, target).unwrap();
        history.buffer().eval().unwrap();
        history.undo_append(2).unwrap();
        assert_eq!(read(&history), [1.0, 2.0]);
        history.append_on(&rows(&[8.0]), 4096, target).unwrap();
        assert_eq!(read(&history), [1.0, 2.0, 8.0]);
        // Nothing appended since: a second undo changes nothing.
        history.undo_append(3).unwrap();
        assert_eq!(read(&history), [1.0, 2.0, 8.0]);
        assert!(history.undo_append(4).is_err());
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn undo_strips_only_the_last_of_several_pending_appends() {
        let target = StreamOrDevice::default();
        let mut history = History::exact(rows(&[1.0]), 1).unwrap();
        // Three appends that nothing evaluates, as the indexer history is
        // below the indexer budget.
        for value in [2.0, 3.0, 4.0] {
            history.append_on(&rows(&[value]), 4096, target).unwrap();
        }
        history.undo_append(3).unwrap();
        assert_eq!(read(&history), [1.0, 2.0, 3.0]);
    }
}
