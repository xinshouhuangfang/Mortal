pub mod game;
mod board;
#[cfg(feature = "pymod")]
mod one_vs_three;
mod result;

pub use game::{BatchGame, Index};
pub use board::{Board, BoardState, Poll};
pub use result::GameResult;

#[cfg(feature = "pymod")]
use crate::py_helper::add_submodule;
#[cfg(feature = "pymod")]
use one_vs_three::OneVsThree;

#[cfg(feature = "pymod")]
use pyo3::prelude::*;

#[cfg(feature = "pymod")]
pub(crate) fn register_module(
    py: Python<'_>,
    prefix: &str,
    super_mod: &Bound<'_, PyModule>,
) -> PyResult<()> {
    let m = PyModule::new(py, "arena")?;
    m.add_class::<OneVsThree>()?;
    add_submodule(py, prefix, super_mod, &m)
}
