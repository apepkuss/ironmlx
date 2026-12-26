//! The proposals of a verification window as a tree. Row 0 is the token the
//! window continues from; every other row follows its parent row. A row's
//! state, keys and position are those of decoding its path token by token,
//! so a plain chain is the tree whose rows follow one another.
use anyhow::{ensure, Result};
use mlx::Array;
use std::{cell::RefCell, rc::Rc};

pub(super) const MAX_ROWS: usize = 8;

pub(super) struct WindowTree {
    parents: Vec<i32>,
    depths: Vec<i32>,
    /// `[rows]` i32, -1 for row 0.
    array: Array,
}

impl WindowTree {
    pub(super) fn new(parents: &[i32]) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&parents.len())
                && parents[0] == -1
                && parents
                    .iter()
                    .enumerate()
                    .skip(1)
                    .all(|(row, &p)| p >= 0 && (p as usize) < row),
            "invalid window tree {parents:?}"
        );
        let mut depths: Vec<i32> = Vec::with_capacity(parents.len());
        for &p in parents {
            depths.push(if p < 0 { 0 } else { depths[p as usize] + 1 });
        }
        Ok(Self {
            parents: parents.to_vec(),
            depths,
            array: Array::try_from((parents, [parents.len() as i32]))?,
        })
    }

    pub(super) fn rows(&self) -> usize {
        self.parents.len()
    }
    pub(super) fn parents(&self) -> &[i32] {
        &self.parents
    }
    pub(super) fn depths(&self) -> &[i32] {
        &self.depths
    }
    pub(super) fn array(&self) -> &Array {
        &self.array
    }

    pub(super) fn is_chain(&self) -> bool {
        (-1..)
            .zip(&self.parents)
            .all(|(row, &parent)| row == parent)
    }

    /// The rows from row 0 down to `row`.
    pub(super) fn path(&self, row: usize) -> Vec<i32> {
        let mut path = vec![row as i32];
        while let Some(&p) = self.parents.get(path[path.len() - 1] as usize) {
            if p < 0 {
                break;
            }
            path.push(p);
        }
        path.reverse();
        path
    }
}

thread_local! {
    static ARMED: RefCell<Option<Rc<WindowTree>>> = const { RefCell::new(None) };
    static CHAINS: RefCell<Vec<Rc<WindowTree>>> = const { RefCell::new(Vec::new()) };
}

/// The window verified on this thread is `tree` until this is dropped. Its
/// layers then keep their rows pending until a path is committed.
pub(super) struct Armed;

pub(super) fn arm(tree: WindowTree) -> Armed {
    arm_shared(&Rc::new(tree))
}

/// [`arm`] for a tree armed more than once, as one request's part of a window
/// it shares with others is.
pub(super) fn arm_shared(tree: &Rc<WindowTree>) -> Armed {
    ARMED.set(Some(Rc::clone(tree)));
    Armed
}

impl Drop for Armed {
    fn drop(&mut self) {
        ARMED.set(None);
    }
}

pub(super) fn armed() -> Option<Rc<WindowTree>> {
    ARMED.with_borrow(Clone::clone)
}

/// The armed tree, which then has `rows` rows, or the chain of that many.
pub(super) fn current(rows: usize) -> Result<Rc<WindowTree>> {
    if let Some(tree) = armed() {
        ensure!(
            tree.rows() == rows,
            "window of {rows} rows under a tree of {}",
            tree.rows()
        );
        return Ok(tree);
    }
    ensure!(
        (1..=MAX_ROWS).contains(&rows),
        "invalid window of {rows} rows"
    );
    CHAINS.with_borrow_mut(|chains| {
        while chains.len() < rows {
            let parents: Vec<i32> = (-1..chains.len() as i32).collect();
            chains.push(Rc::new(WindowTree::new(&parents)?));
        }
        Ok(Rc::clone(&chains[rows - 1]))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_follow_their_parents() -> Result<()> {
        let tree = WindowTree::new(&[-1, 0, 0, 1, 2, 4])?;
        assert_eq!(tree.depths(), [0, 1, 1, 2, 2, 3]);
        assert_eq!(tree.path(5), [0, 2, 4, 5]);
        assert_eq!(current(3)?.parents(), [-1, 0, 1]);
        assert!(WindowTree::new(&[-1, 1]).is_err());
        assert!(WindowTree::new(&[0]).is_err());
        {
            let _armed = arm(tree);
            assert_eq!(current(6)?.path(3), [0, 1, 3]);
            assert!(current(5).is_err());
        }
        assert!(armed().is_none());
        Ok(())
    }
}
