//! This module includes essential mahjong algorithms including agari, shanten,
//! single-player calculators and score lookups.

pub mod agari;
pub(crate) mod fan;
pub mod point;
pub mod shanten;
pub mod sp;

use crate::py_helper::add_submodule;

use pyo3::prelude::*;

fn keep_score(counts: &[u8; 34], t: usize) -> i32 {
    let c = counts[t] as i32;
    if t >= 27 {
        return c * 4;
    }
    let suit = t / 9;
    let mut nb = 0;
    for d in [-2i32, -1, 1, 2] {
        let u = t as i32 + d;
        if (0..27).contains(&u) && (u as usize) / 9 == suit {
            nb += counts[u as usize] as i32;
        }
    }
    c * 4 + nb
}

fn parse_tehai(tehai: &[u8]) -> PyResult<[u8; 34]> {
    if tehai.len() != 34 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tehai must have exactly 34 entries",
        ));
    }
    let mut tiles = [0u8; 34];
    for i in 0..34 {
        tiles[i] = tehai[i].min(4);
    }
    Ok(tiles)
}

/// Shanten number of a 34-length tile-count hand.
///
/// `len_div3` is the number of concealed meld slots left, i.e. 4 for a fully
/// concealed hand, 3 with one open meld, and so on. Returns -1 for a complete
/// hand, matching `PlayerState.shanten`.
/// Local-rules fan count. `fuuro` are open melds (tile ids), `ankans` are
/// concealed kan tiles.
#[pyfunction(name = "fan")]
fn calc_fan(tehai: Vec<u8>, fuuro: Vec<Vec<u8>>, ankans: Vec<u8>) -> PyResult<i32> {
    let tiles = parse_tehai(&tehai)?;
    Ok(fan::local_fan(&tiles, &fuuro, &ankans))
}

#[pyfunction(name = "shanten")]
fn calc_shanten(tehai: Vec<u8>, len_div3: u8) -> PyResult<i8> {
    let tiles = parse_tehai(&tehai)?;
    Ok(shanten::calc_all(&tiles, len_div3.min(4)))
}

/// Returns the legal discard that minimizes shanten, breaking ties by the
/// largest ukeire (number of tiles that reduce shanten) and then by the least
/// "useful" tile. `legal` is a 34-length flag list. Returns -1 if no legal
/// discard is given.
#[pyfunction]
fn best_discard(tehai: Vec<u8>, len_div3: u8, legal: Vec<bool>) -> PyResult<i32> {
    let tiles = parse_tehai(&tehai)?;
    if legal.len() != 34 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "legal must have exactly 34 entries",
        ));
    }
    let nd = len_div3.min(4);
    let mut best: Option<(i8, i32, i32, usize)> = None;
    for t in 0..34 {
        if !legal[t] || tiles[t] == 0 {
            continue;
        }
        let mut c2 = tiles;
        c2[t] -= 1;
        let s = shanten::calc_all(&c2, nd);
        let mut ukeire = 0i32;
        for u in 0..34 {
            let left = 4u8.saturating_sub(c2[u]);
            if left == 0 {
                continue;
            }
            let mut c3 = c2;
            c3[u] += 1;
            if shanten::calc_all(&c3, nd) < s {
                ukeire += left as i32;
            }
        }
        let key = (s, -ukeire, keep_score(&tiles, t), t);
        if best.map_or(true, |b| key < b) {
            best = Some(key);
        }
    }
    Ok(best.map_or(-1, |(_, _, _, t)| t as i32))
}

pub(crate) fn register_module(
    py: Python<'_>,
    prefix: &str,
    super_mod: &Bound<'_, PyModule>,
) -> PyResult<()> {
    let m = PyModule::new(py, "algo")?;
    m.add_function(wrap_pyfunction!(calc_shanten, &m)?)?;
    m.add_function(wrap_pyfunction!(calc_fan, &m)?)?;
    m.add_function(wrap_pyfunction!(best_discard, &m)?)?;
    add_submodule(py, prefix, super_mod, &m)
}
