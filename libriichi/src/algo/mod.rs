//! This module includes essential mahjong algorithms including agari, shanten,
//! fan and score lookups.

pub mod agari;
pub(crate) mod fan;
pub mod point;
pub mod shanten;
pub mod hand_dp;

#[cfg(feature = "pymod")]
use crate::py_helper::add_submodule;

#[cfg(feature = "pymod")]
use pyo3::prelude::*;

pub(crate) fn keep_score(counts: &[u8; 34], t: usize) -> i32 {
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

#[cfg(feature = "pymod")]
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
#[cfg(feature = "pymod")]
#[pyfunction(name = "fan")]
fn calc_fan(tehai: Vec<u8>, fuuro: Vec<Vec<u8>>, ankans: Vec<u8>) -> PyResult<i32> {
    let tiles = parse_tehai(&tehai)?;
    Ok(fan::local_fan(&tiles, &fuuro, &ankans))
}

#[cfg(feature = "pymod")]
#[pyfunction(name = "shanten")]
fn calc_shanten(tehai: Vec<u8>, len_div3: u8) -> PyResult<i8> {
    let tiles = parse_tehai(&tehai)?;
    Ok(shanten::calc_all(&tiles, len_div3.min(4)))
}

/// Returns the legal discard that minimizes shanten, breaking ties by the
/// largest ukeire (number of tiles that reduce shanten) and then by the least
/// "useful" tile. `legal` is a 34-length flag list. Returns -1 if no legal
/// discard is given.
#[cfg(feature = "pymod")]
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

/// Rust equivalent of `heuristic_v2.best_discard_v2`.
pub fn best_discard_v2(
    tiles: &[u8; 34],
    len_div3: u8,
    legal: &[bool; 34],
    seen: &[u8; 34],
) -> i32 {
    let nd = len_div3.min(4);
    let mut best: Option<(i8, i32, i32, usize)> = None;
    for t in 0..34 {
        if !legal[t] || tiles[t] == 0 {
            continue;
        }
        let mut c2 = *tiles;
        c2[t] -= 1;
        let s = shanten::calc_all(&c2, nd);
        let mut ukeire = 0i32;
        for u in 0..34 {
            let rem = 4i32 - seen[u] as i32;
            if rem <= 0 {
                continue;
            }
            let mut c3 = c2;
            c3[u] += 1;
            if shanten::calc_all(&c3, nd) < s {
                ukeire += rem;
            }
        }
        let key = (s, -ukeire, keep_score(tiles, t), t);
        if best.map_or(true, |b| key < b) {
            best = Some(key);
        }
    }
    best.map_or(-1, |(_, _, _, t)| t as i32)
}

fn best_tenpai_waits(c3: &[u8; 34], nd: u8, seen: &[u8; 34]) -> i32 {
    let mut best = 0i32;
    let mut tried = [false; 34];
    for w in 0..34 {
        if c3[w] == 0 || tried[w] {
            continue;
        }
        tried[w] = true;
        let mut c4 = *c3;
        c4[w] -= 1;
        if shanten::calc_all(&c4, nd) != 0 {
            continue;
        }
        let mut cnt = 0i32;
        for v in 0..34 {
            let rem = 4i32 - seen[v] as i32;
            if rem <= 0 || c4[v] >= 4 {
                continue;
            }
            let mut c5 = c4;
            c5[v] += 1;
            if shanten::calc_all(&c5, nd) == -1 {
                cnt += rem;
            }
        }
        if cnt > best {
            best = cnt;
        }
    }
    best
}

/// Two-step improvement evaluation at 1-shanten.
///
/// Among discards with the minimum shanten, if that shanten is 1, value each
/// discard by
///   sum over draws u that reach tenpai:  rem[u] * best_wait_quality(c2 + u)
/// where best_wait_quality is the best live winning-tile count obtainable by
/// discarding one tile from the resulting 14-tile hand.  Otherwise behaves
/// like heuristic_v2 (max live ukeire, then keep_score, then tile id).
#[cfg(feature = "pymod")]
#[pyfunction]
fn best_discard_2step(
    tehai: Vec<u8>,
    len_div3: u8,
    legal: Vec<bool>,
    seen: Vec<u8>,
) -> PyResult<i32> {
    let tiles = parse_tehai(&tehai)?;
    if legal.len() != 34 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "legal must have exactly 34 entries",
        ));
    }
    if seen.len() != 34 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "seen must have exactly 34 entries",
        ));
    }
    let seen_arr: [u8; 34] = seen.try_into().unwrap();
    let nd = len_div3.min(4);
    let mut base: Vec<(usize, [u8; 34], i8)> = Vec::new();
    let mut min_s: Option<i8> = None;
    for t in 0..34 {
        if !legal[t] || tiles[t] == 0 {
            continue;
        }
        let mut c2 = tiles;
        c2[t] -= 1;
        let s = shanten::calc_all(&c2, nd);
        if min_s.map_or(true, |m| s < m) {
            min_s = Some(s);
        }
        base.push((t, c2, s));
    }
    let Some(ms) = min_s else {
        return Ok(-1);
    };
    let mut best: Option<(i8, i32, i32, i32, usize)> = None;
    for (t, c2, s) in base {
        if s != ms {
            continue;
        }
        let mut u1 = 0i32;
        let mut improving: Vec<(i32, [u8; 34])> = Vec::new();
        for u in 0..34 {
            let rem = 4i32 - seen_arr[u] as i32;
            if rem <= 0 {
                continue;
            }
            let mut c3 = c2;
            c3[u] += 1;
            if shanten::calc_all(&c3, nd) < s {
                u1 += rem;
                if s == 1 {
                    improving.push((rem, c3));
                }
            }
        }
        if s == 1 {
            let mut val = 0i32;
            for (rem, c3) in improving {
                if shanten::calc_all(&c3, nd) == 0 {
                    let w = best_tenpai_waits(&c3, nd, &seen_arr);
                    val += rem * w;
                }
            }
            let key = (s, -val, -u1, keep_score(&tiles, t), t);
            if best.map_or(true, |b| key < b) {
                best = Some(key);
            }
        } else {
            let key = (s, -u1, 0, keep_score(&tiles, t), t);
            if best.map_or(true, |b| key < b) {
                best = Some(key);
            }
        }
    }
    Ok(best.map_or(-1, |(_, _, _, _, t)| t as i32))
}

#[cfg(feature = "pymod")]
pub(crate) fn register_module(
    py: Python<'_>,
    prefix: &str,
    super_mod: &Bound<'_, PyModule>,
) -> PyResult<()> {
    let m = PyModule::new(py, "algo")?;
    m.add_function(wrap_pyfunction!(calc_shanten, &m)?)?;
    m.add_function(wrap_pyfunction!(calc_fan, &m)?)?;
    m.add_function(wrap_pyfunction!(best_discard, &m)?)?;
    m.add_function(wrap_pyfunction!(best_discard_2step, &m)?)?;
    add_submodule(py, prefix, super_mod, &m)
}
