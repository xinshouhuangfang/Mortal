#[cfg(feature = "pymod")]
use crate::py_helper::add_submodule;

#[cfg(feature = "pymod")]
use pyo3::prelude::*;

/// Older layouts (v1-v5) also had rows for rules that do not exist here.
pub const OBS_VERSION: u32 = 6;

pub const ACTION_SPACE: usize = 37 // discard | kan (choice)
                              + 1  // riichi
                              + 3  // chi
                              + 1  // pon
                              + 1  // kan (decide)
                              + 1  // agari
                              + 1  // ryukyoku
                              + 1; // pass
// = 46
pub const GRP_SIZE: usize = 7;

#[inline]
pub const fn obs_shape(version: u32) -> (usize, usize) {
    match version {
        OBS_VERSION => (427, 34),
        _ => panic!("unsupported obs version, see mortal/ppo/convert_v6.py"),
    }
}

#[inline]
pub const fn oracle_obs_shape(version: u32) -> (usize, usize) {
    match version {
        OBS_VERSION => (217, 34),
        _ => panic!("unsupported obs version"),
    }
}

#[cfg(feature = "pymod")]
pub(crate) fn register_module(
    py: Python<'_>,
    prefix: &str,
    super_mod: &Bound<'_, PyModule>,
) -> PyResult<()> {
    #[pyfunction(name = "obs_shape")]
    fn obs_shape_py(version: u32) -> (usize, usize) {
        obs_shape(version)
    }
    #[pyfunction(name = "oracle_obs_shape")]
    fn oracle_obs_shape_py(version: u32) -> (usize, usize) {
        oracle_obs_shape(version)
    }

    let m = PyModule::new(py, "consts")?;
    m.add_function(wrap_pyfunction!(obs_shape_py, &m)?)?;
    m.add_function(wrap_pyfunction!(oracle_obs_shape_py, &m)?)?;
    m.add("OBS_VERSION", OBS_VERSION)?;
    m.add("ACTION_SPACE", ACTION_SPACE)?;
    m.add("GRP_SIZE", GRP_SIZE)?;
    add_submodule(py, prefix, super_mod, &m)
}
