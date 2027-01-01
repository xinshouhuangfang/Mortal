use super::{BatchAgent, InvisibleState};
use crate::algo::shanten;
use crate::algo::best_discard_v2;
use crate::mjai::{Event, EventExt};
use crate::state::PlayerState;
use crate::{must_tile};

use anyhow::{Context, Result};
use pyo3::intern;
use pyo3::prelude::*;

/// Optional rule tweaks on top of the frozen v2 heuristic. The default
/// (empty) variant keeps v2 behavior bit-for-bit.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct V2Variant {
    pub fan: bool,
    pub pon: bool,
    pub pon0: bool,
    pub pon_margin: i32,
}

impl V2Variant {
    pub(crate) fn parse(s: &str) -> Self {
        Self {
            fan: s.contains("fan"),
            pon: s.contains("pon"),
            pon0: s.contains("pon0"),
            pon_margin: if s.contains("pon2") { 2 } else { 1 },
        }
    }
}

/// Native Rust port of `mortal/heuristic_v2.py`.
///
/// Computes the v2 policy directly from `PlayerState`, avoiding per-decision
/// Python/PyO3 overhead and full observation encoding.
pub struct HeuristicV2BatchAgent {
    name: String,
    variant: V2Variant,
    player_ids: Vec<u8>,
}

impl HeuristicV2BatchAgent {
    pub fn new(engine: PyObject, player_ids: &[u8]) -> Result<Self> {
        let (name, variant) = Python::with_gil(|py| {
            let obj = engine.bind_borrowed(py);
            let name = obj
                .getattr(intern!(py, "name"))
                .ok()
                .and_then(|v| v.extract::<String>().ok())
                .unwrap_or_else(|| "v2".to_owned());
            let variant = obj
                .getattr(intern!(py, "variant"))
                .ok()
                .and_then(|v| v.extract::<String>().ok())
                .unwrap_or_default();
            Ok::<(String, String), anyhow::Error>((name, variant))
        })?;
        Ok(Self {
            name,
            variant: V2Variant::parse(&variant),
            player_ids: player_ids.to_vec(),
        })
    }
}

fn calc_len_div3(counts: &[u8; 34]) -> u8 {
    let sum: u32 = counts.iter().map(|&c| c as u32).sum();
    let missing = 14u32.saturating_sub(sum) / 3;
    4u8.saturating_sub(missing as u8)
}

fn live_ukeire(counts: &[u8; 34], nd: u8, seen: &[u8; 34]) -> i32 {
    let s = shanten::calc_all(counts, nd);
    let mut total = 0i32;
    for u in 0..34 {
        let rem = 4 - seen[u] as i32;
        if rem <= 0 || counts[u] >= 4 {
            continue;
        }
        let mut c = *counts;
        c[u] += 1;
        if shanten::calc_all(&c, nd) < s {
            total += rem;
        }
    }
    total
}

fn best_discard_v2_fan(
    tiles: &[u8; 34],
    len_div3: u8,
    legal: &[bool; 34],
    seen: &[u8; 34],
    fuuro: &[Vec<u8>],
    ankans: &[u8],
) -> i32 {
    use crate::algo::fan::local_fan;
    let nd = len_div3.min(4);
    let mut best: Option<(i8, i32, i32, usize)> = None;
    for t in 0..34 {
        if !legal[t] || tiles[t] == 0 {
            continue;
        }
        let mut c2 = *tiles;
        c2[t] -= 1;
        let s = shanten::calc_all(&c2, nd);
        let score = if s == 0 {
            let mut ev = 0i32;
            for u in 0..34 {
                let rem = 4i32 - seen[u] as i32;
                if rem <= 0 || c2[u] >= 4 {
                    continue;
                }
                let mut c3 = c2;
                c3[u] += 1;
                if shanten::calc_all(&c3, nd) == -1 {
                    ev += rem * local_fan(&c3, fuuro, ankans);
                }
            }
            ev
        } else {
            let mut uk = 0i32;
            for u in 0..34 {
                let rem = 4i32 - seen[u] as i32;
                if rem <= 0 || c2[u] >= 4 {
                    continue;
                }
                let mut c3 = c2;
                c3[u] += 1;
                if shanten::calc_all(&c3, nd) < s {
                    uk += rem;
                }
            }
            uk
        };
        let key = (s, -score, crate::algo::keep_score(tiles, t), t);
        if best.map_or(true, |b| key < b) {
            best = Some(key);
        }
    }
    best.map_or(-1, |(_, _, _, t)| t as i32)
}

fn should_pon(
    counts: &[u8; 34],
    len_div3: u8,
    seen: &[u8; 34],
    pass_tile: usize,
    variant: V2Variant,
) -> bool {
    if counts[pass_tile] < 2 {
        return false;
    }
    let nd = len_div3.min(4);
    let s_now = shanten::calc_all(counts, nd);
    let mut h = *counts;
    h[pass_tile] -= 2;
    let mut legal2 = [false; 34];
    for (t, &c) in h.iter().enumerate() {
        legal2[t] = c > 0;
    }
    let nd2 = len_div3.saturating_sub(1).min(4);
    let t = best_discard_v2(&h, nd2, &legal2, seen);
    if t < 0 {
        return false;
    }
    let mut c = h;
    c[t as usize] -= 1;
    let s_pon = shanten::calc_all(&c, nd2);
    if s_pon < s_now {
        return true;
    }
    if s_pon == s_now && variant.pon {
        if variant.pon0 && s_now != 0 {
            return false;
        }
        let uk_now = live_ukeire(counts, nd, seen);
        let uk_pon = live_ukeire(&c, nd2, seen);
        if uk_pon > 0 && uk_pon >= uk_now + variant.pon_margin {
            return true;
        }
    }
    false
}

fn kan_tile(state: &PlayerState, cans: crate::state::ActionCandidate) -> Result<crate::tile::Tile> {
    // Mimic MortalBatchAgent's kan-select behavior when Python v2 returns 42.
    // The kan-select observation mask is the union of the daiminkan target tile
    // (if any), ankan candidates, and kakan candidates; v2 returns the smallest
    // tile id present in that mask.
    let mut selected: Option<u8> = None;
    let mut consider = |tile_id: u8| {
        selected = Some(selected.map_or(tile_id, |x| x.min(tile_id)));
    };
    if cans.can_daiminkan {
        let t = state
            .last_kawa_tile()
            .context("daiminkan without last kawa tile")?;
        consider(t.as_usize() as u8);
    }
    if cans.can_ankan {
        for &t in state.ankan_candidates() {
            consider(t.as_usize() as u8);
        }
    }
    if cans.can_kakan {
        for &t in state.kakan_candidates() {
            consider(t.as_usize() as u8);
        }
    }
    let tile_id = selected.unwrap_or(0);
    Ok(must_tile!(tile_id as usize))
}

pub(crate) fn choose_event_variant(
    state: &PlayerState,
    actor: u8,
    variant: V2Variant,
) -> Result<EventExt> {
    let cans = state.last_cans();

    // 43: agari (tsumo or chankan ron)
    if cans.can_agari() {
        return Ok(EventExt::no_meta(Event::Hora {
            actor,
            target: cans.target_actor,
            deltas: None,
            ura_markers: None,
        }));
    }

    // 42: kan (daiminkan / ankan / kakan)
    if cans.can_kan() {
        let tile = kan_tile(state, cans)?;
        let ev = if cans.can_daiminkan {
            Event::Daiminkan {
                actor,
                target: cans.target_actor,
                pai: tile,
                consumed: [tile; 3],
            }
        } else if cans.can_ankan && state.ankan_candidates().contains(&tile) {
            Event::Ankan {
                actor,
                consumed: [tile; 4],
            }
        } else {
            Event::Kakan {
                actor,
                pai: tile,
                consumed: [tile; 3],
            }
        };
        return Ok(EventExt::no_meta(ev));
    }

    // Discard: v2 best_discard_v2
    if cans.can_discard {
        let counts = state.tehai();
        let cand = state.discard_candidates_aka();
        let mut legal = [false; 34];
        legal.copy_from_slice(&cand[..34]);
        if legal.iter().any(|&x| x) {
            let len_div3 = calc_len_div3(&counts);
            let seen = state.tiles_seen_snapshot();
            let tile = if variant.fan {
                let mut fuuro: Vec<Vec<u8>> = state.pons().iter().map(|&t| vec![t; 3]).collect();
                fuuro.extend(state.minkans().iter().map(|&t| vec![t; 4]));
                best_discard_v2_fan(&counts, len_div3, &legal, &seen, &fuuro, state.ankans())
            } else {
                best_discard_v2(&counts, len_div3, &legal, &seen)
            };
            if tile >= 0 {
                let pai = must_tile!(tile as usize);
                let tsumogiri = state.last_self_tsumo().is_some_and(|t| t == pai);
                return Ok(EventExt::no_meta(Event::Dahai {
                    actor,
                    pai,
                    tsumogiri,
                }));
            }
        }
    }

    // 41: pon (v2 `_should_pon`)
    if cans.can_pon {
        if let Some(p_tile) = state.last_kawa_tile() {
            let counts = state.tehai();
            let len_div3 = calc_len_div3(&counts);
            let seen = state.tiles_seen_snapshot();
            if should_pon(&counts, len_div3, &seen, p_tile.as_usize(), variant) {
                return Ok(EventExt::no_meta(Event::Pon {
                    actor,
                    target: cans.target_actor,
                    pai: p_tile,
                    consumed: [p_tile; 2],
                }));
            }
        }
    }

    // 45: pass / none
    Ok(EventExt::no_meta(Event::None))
}

impl BatchAgent for HeuristicV2BatchAgent {
    #[inline]
    fn name(&self) -> String {
        self.name.clone()
    }

    #[inline]
    fn set_scene(
        &mut self,
        _: usize,
        _: &[EventExt],
        _: &PlayerState,
        _: Option<InvisibleState>,
    ) -> Result<()> {
        Ok(())
    }

    #[inline]
    fn get_reaction(
        &mut self,
        index: usize,
        _: &[EventExt],
        state: &PlayerState,
        _: Option<InvisibleState>,
    ) -> Result<EventExt> {
        choose_event_variant(state, self.player_ids[index], self.variant)
    }
}
