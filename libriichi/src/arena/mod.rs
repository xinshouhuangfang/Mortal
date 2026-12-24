pub mod game;
mod board;
mod one_vs_three;
mod result;

pub use game::{BatchGame, Index};
pub use board::Board;
pub use result::GameResult;

use crate::py_helper::add_submodule;
use one_vs_three::OneVsThree;

use pyo3::prelude::*;

pub(crate) fn register_module(
    py: Python<'_>,
    prefix: &str,
    super_mod: &Bound<'_, PyModule>,
) -> PyResult<()> {
    let m = PyModule::new(py, "arena")?;
    m.add_class::<OneVsThree>()?;
    add_submodule(py, prefix, super_mod, &m)
}
