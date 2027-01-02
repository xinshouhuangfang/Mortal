//! Expected score of a hand by backward induction over the remaining draws.
//!
//! Nodes are hands after a discard. A draw either wins, lowers the shanten
//! number or, within a small budget, changes the hand without progress. All
//! tiles are assumed to be drawn in proportion to their unseen copies.

use super::fan::local_fan;
use super::shanten::{DrawShanten, calc_all, calc_toitoi};
use ahash::AHashMap;
use std::rc::Rc;

pub const MAX_DRAWS: usize = 21;
type Values = [f32; MAX_DRAWS + 1];

pub struct HandDp<'a> {
    pub root: [u8; 34],
    pub seen: &'a [u8; 34],
    pub fuuro: Vec<Vec<u8>>,
    pub ankans: &'a [u8],
    /// Probability that someone else wins before the next own draw, by draws left.
    pub hazard: &'a [f32],
    /// Score when somebody else wins, and per fan when winning.
    pub loss: f32,
    pub win: f32,
    /// Expected number of times per round an unseen copy's kind is discarded,
    /// relative to random discards of the three others.
    pub pon_rate: f32,
    pub unseen: f32,
    pub memo: AHashMap<u128, Rc<Values>>,
    /// The evaluation is worthless once `memo` has grown beyond this.
    pub limit: usize,
}

impl HandDp<'_> {
    fn key(hand: &[u8; 34], pons: &[u8], budget: u8) -> u128 {
        let mut k = hand.iter().fold(0_u128, |k, &c| (k << 3) | u128::from(c));
        let mut p = [63_u8; 4];
        p[..pons.len()].copy_from_slice(pons);
        p.sort_unstable();
        for t in p {
            k = (k << 6) | u128::from(t);
        }
        (k << 2) | u128::from(budget)
    }

    fn live(&self, hand: &[u8; 34], t: usize) -> f32 {
        let drawn = hand[t].saturating_sub(self.root[t]);
        f32::from(4_u8.saturating_sub(self.seen[t] + drawn))
    }

    /// Values by draws left of `hand` (3n+1 tiles) with `pons` called since the root.
    pub fn eval(&mut self, hand: &[u8; 34], len_div3: u8, pons: &mut Vec<u8>, budget: u8) -> Rc<Values> {
        let key = Self::key(hand, pons, budget);
        if let Some(v) = self.memo.get(&key) {
            return Rc::clone(v);
        }
        if self.memo.len() >= self.limit {
            return Rc::new([0.; MAX_DRAWS + 1]);
        }
        let calc = DrawShanten::new(hand, len_div3);
        let s = calc.shanten;
        // (probability, value of the best continuation by draws left after it)
        let mut draws: Vec<(f32, Values)> = vec![];
        for x in 0..34 {
            let p = self.live(hand, x) / self.unseen;
            if p <= 0. || hand[x] >= 4 {
                continue;
            }
            let next = calc.draw(x);
            let mut full = *hand;
            full[x] += 1;
            if next == -1 {
                let mut fuuro = self.fuuro.clone();
                fuuro.extend(pons.iter().map(|&t| vec![t; 3]));
                let v = self.win * local_fan(&full, &fuuro, self.ankans) as f32;
                draws.push((p, [v; MAX_DRAWS + 1]));
                continue;
            }
            let b = if next < s { budget } else if budget > 0 { budget - 1 } else { continue };
            let v = self.best_discard(&mut full, len_div3, pons, next, b, x);
            draws.push((p, v));
        }
        let mut calls: Vec<(f32, Values)> = vec![];
        if s > 0 || budget > 0 {
            for x in 0..34 {
                let p = 3. * self.pon_rate * self.live(hand, x) / self.unseen;
                if hand[x] < 2 || p <= 0. {
                    continue;
                }
                let mut rest = *hand;
                rest[x] -= 2;
                let next = calc_all(&rest, len_div3 - 1);
                let b = if next < s { budget } else if next == s && budget > 0 { budget - 1 } else { continue };
                pons.push(x as u8);
                let v = self.best_discard(&mut rest, len_div3 - 1, pons, next, b, 99);
                pons.pop();
                calls.push((p, v));
            }
        }
        let mut ret = [0.; MAX_DRAWS + 1];
        for n in 1..=MAX_DRAWS {
            let stay = ret[n - 1];
            let mut v = stay;
            for (p, w) in &draws {
                v += p * (w[n - 1] - stay).max(0.);
            }
            let q = self.hazard[n];
            v = q * self.loss + (1. - q) * v;
            let mut u = v;
            for (p, w) in &calls {
                u += p.min(1.) * (w[n] - v).max(0.);
            }
            ret[n] = u;
        }
        let ret = Rc::new(ret);
        self.memo.insert(key, Rc::clone(&ret));
        ret
    }

    /// Elementwise best over the discards that keep the shanten at `s`.
    fn best_discard(&mut self, full: &mut [u8; 34], len_div3: u8, pons: &mut Vec<u8>, s: i8, budget: u8, drawn: usize) -> Values {
        let mut best = [f32::MIN; MAX_DRAWS + 1];
        for d in 0..34 {
            if full[d] == 0 || d == drawn {
                continue;
            }
            full[d] -= 1;
            if calc_all(full, len_div3) == s {
                let hand = *full;
                let v = self.eval(&hand, len_div3, pons, budget);
                for (b, v) in best.iter_mut().zip(v.iter()) {
                    *b = b.max(*v);
                }
            }
            full[d] += 1;
        }
        best
    }
}

/// Probability that another player wins before the next own draw, by the own
/// draws left (iter13 against three heuristic v2, 4000 games).
pub const HAZARD: [f32; MAX_DRAWS + 1] = [
    0.8913, 0.1629, 0.128, 0.1609, 0.1467, 0.134, 0.1244, 0.1056, 0.0964, 0.0844, 0.0757, 0.0727,
    0.0587, 0.0397, 0.0208, 0.024, 0.0129, 0.0064, 0.0025, 0.001, 0., 0.,
];

/// When two tenpai discards keep the same live waits and fan-weighted waits,
/// prefer the one with a closer all-pungs shape. Restricted to hands with at
/// least two open melds (local rules have no chi, so every meld is a pung or
/// kan), where keeping extra pairs preserves a pon-into-toitoi route.
pub fn toitoi_tie_break(state: &crate::state::PlayerState, action: usize) -> usize {
    if action >= 34 || state.last_self_tsumo().is_none() {
        return action;
    }
    let melds = state.pons().len() + state.minkans().len() + state.ankans().len();
    if melds < 2 {
        return action;
    }
    let hand = state.tehai();
    if hand[action] == 0 {
        return action;
    }
    let l = state.tehai_len_div3_value();
    let seen = state.tiles_seen_snapshot();
    let pons = state.pons().iter().map(|&t| vec![t; 3]);
    let fuuro: Vec<Vec<u8>> =
        pons.chain(state.minkans().iter().map(|&t| vec![t; 4])).collect();
    let ankans = state.ankans();
    let waits_value = |hand: &[u8; 34]| -> (i32, i32) {
        let mut waits = 0i32;
        let mut value = 0i32;
        for u in 0..34 {
            let rem = 4 - seen[u] as i32;
            if rem <= 0 || hand[u] >= 4 {
                continue;
            }
            let mut c = *hand;
            c[u] += 1;
            if calc_all(&c, l) == -1 {
                waits += rem;
                value += rem * local_fan(&c, &fuuro, ankans);
            }
        }
        (waits, value)
    };
    let mut base = hand;
    base[action] -= 1;
    if calc_all(&base, l) != 0 {
        return action;
    }
    let (waits0, value0) = waits_value(&base);
    if waits0 <= 0 {
        return action;
    }
    let toitoi0 = calc_toitoi(&base, l);
    let mut best: Option<(i8, usize)> = None;
    for t in 0..34 {
        if t == action || hand[t] == 0 {
            continue;
        }
        let mut c = hand;
        c[t] -= 1;
        if calc_all(&c, l) != 0 {
            continue;
        }
        if waits_value(&c) != (waits0, value0) {
            continue;
        }
        let toitoi = calc_toitoi(&c, l);
        if toitoi < toitoi0
            && best.is_none_or(|(bt, bidx)| toitoi < bt || (toitoi == bt && t < bidx))
        {
            best = Some((toitoi, t));
        }
    }
    best.map_or(action, |(_, t)| t)
}

/// Decide pon (41) vs pass (45) at a pon opportunity with the same hand DP.
/// Returns the original action on abort or when the value difference is within
/// the 0.05 margin.
pub fn choose_pon(
    state: &crate::state::PlayerState,
    action: usize,
    budgets: &[u8],
    limit: usize,
) -> usize {
    const HORSE: [usize; 11] = [0, 4, 8, 9, 13, 17, 18, 22, 26, 27, 33];
    const MARGIN: f32 = 0.05;
    let hand = state.tehai();
    let seen = state.tiles_seen_snapshot();
    let l = hand.iter().sum::<u8>() / 3;
    let unseen = 136. - seen.iter().map(|&c| f32::from(c)).sum::<f32>();
    let horse = 44. - HORSE.iter().map(|&t| f32::from(seen[t])).sum::<f32>();
    let mult = 1. + 2. * horse / unseen;
    let pons = state.pons().iter().map(|&t| vec![t; 3]);
    let fuuro = pons.chain(state.minkans().iter().map(|&t| vec![t; 4])).collect();
    let mut dp = HandDp {
        root: hand, seen: &seen, fuuro, ankans: state.ankans(), hazard: &HAZARD,
        loss: -2.12 * mult, win: 6. * mult, pon_rate: 0.8, unseen, memo: Default::default(), limit,
    };
    let root_sh = calc_all(&hand, l);
    let budget = budgets.get(root_sh.max(0) as usize).copied().unwrap_or(0);
    let draws = (state.tiles_left_value() as usize / 4).min(MAX_DRAWS);
    let pass = dp.eval(&hand, l, &mut vec![], budget)[draws];
    if dp.memo.len() >= limit {
        return action;
    }
    let Some(tile) = state.last_kawa_tile() else { return action };
    let x = tile.as_usize();
    if hand[x] < 2 {
        return action;
    }
    let mut rest = hand;
    rest[x] -= 2;
    let mut pons = vec![x as u8];
    let mut best = f32::MIN;
    for dd in 0..34 {
        if rest[dd] == 0 {
            continue;
        }
        let mut h2 = rest;
        h2[dd] -= 1;
        let s2 = calc_all(&h2, l - 1);
        let b2 = budgets.get(s2.max(0) as usize).copied().unwrap_or(0);
        let v = dp.eval(&h2, l - 1, &mut pons, b2)[draws];
        if dp.memo.len() >= limit {
            return action;
        }
        if v > best {
            best = v;
        }
    }
    if pass > best + MARGIN {
        45
    } else if best > pass + MARGIN && root_sh >= 1 {
        41
    } else {
        action
    }
}

/// The candidate with the best value; `cands[0]` is kept on ties or when the
/// hand is too complex.
pub fn choose(state: &crate::state::PlayerState, cands: &[usize], budgets: &[u8], limit: usize) -> usize {
    const HORSE: [usize; 11] = [0, 4, 8, 9, 13, 17, 18, 22, 26, 27, 33];
    let hand = state.tehai();
    let seen = state.tiles_seen_snapshot();
    let l = hand.iter().sum::<u8>() / 3;
    let unseen = 136. - seen.iter().map(|&c| f32::from(c)).sum::<f32>();
    let horse = 44. - HORSE.iter().map(|&t| f32::from(seen[t])).sum::<f32>();
    let mult = 1. + 2. * horse / unseen;
    let pons = state.pons().iter().map(|&t| vec![t; 3]);
    let fuuro = pons.chain(state.minkans().iter().map(|&t| vec![t; 4])).collect();
    let mut dp = HandDp {
        root: hand, seen: &seen, fuuro, ankans: state.ankans(), hazard: &HAZARD,
        loss: -2.12 * mult, win: 6. * mult, pon_rate: 0.8, unseen, memo: Default::default(), limit,
    };
    let root_sh = calc_all(&hand, l);
    let budget = budgets.get(root_sh.max(0) as usize).copied().unwrap_or(0);
    let draws = (state.tiles_left_value() as usize / 4).min(MAX_DRAWS);
    let mut best = (f32::MIN, cands[0]);
    let mut vals = Vec::with_capacity(cands.len());
    for &d in cands {
        let mut h = hand;
        h[d] -= 1;
        let v = dp.eval(&h, l, &mut vec![], budget)[draws];
        if dp.memo.len() >= limit {
            return cands[0];
        }
        vals.push(v);
        if v > best.0 {
            best = (v, d);
        }
    }
    // At 3-shanten the normal budget is zero, so DP only distinguishes
    // immediate shanten-reducing draws. If the top-value candidates tie and
    // include both an honor and a simple tile (rank 2-8), the tie is about
    // floating-tile shape improvement: re-evaluate with one improvement budget
    // and fall back to the old choice if the node limit is reached.
    if root_sh == 3 && budget == 0 && cands.len() > 1 {
        let mut top = f32::MIN;
        let mut second = f32::MIN;
        for &v in &vals {
            if v > top {
                second = top;
                top = v;
            } else if v > second {
                second = v;
            }
        }
        if top - second <= 1e-6 {
            let mut has_honor = false;
            let mut has_simple = false;
            for (&d, &v) in cands.iter().zip(vals.iter()) {
                if top - v <= 1e-6 {
                    if d >= 27 {
                        has_honor = true;
                    } else if (1..=7).contains(&(d % 9)) {
                        has_simple = true;
                    }
                }
            }
            if has_honor && has_simple {
                drop(dp);
                let pons = state.pons().iter().map(|&t| vec![t; 3]);
                let fuuro2 = pons.chain(state.minkans().iter().map(|&t| vec![t; 4])).collect();
                let mut dp2 = HandDp {
                    root: hand, seen: &seen, fuuro: fuuro2, ankans: state.ankans(),
                    hazard: &HAZARD, loss: -2.12 * mult, win: 6. * mult,
                    pon_rate: 0.8, unseen, memo: Default::default(), limit,
                };
                let mut best2 = (f32::MIN, cands[0]);
                for &d in cands {
                    let mut h = hand;
                    h[d] -= 1;
                    let v = dp2.eval(&h, l, &mut vec![], 1)[draws];
                    if dp2.memo.len() >= limit {
                        return best.1;
                    }
                    if v > best2.0 {
                        best2 = (v, d);
                    }
                }
                return best2.1;
            }
        }
    }
    best.1
}

/// Like [choose], but also evaluates `extra` candidates (same-shanten
/// structural discards) and only replaces the best candidate from `cands` when
/// its value beats that baseline by more than `min_gain`.
///
/// If the node limit is reached while evaluating `cands`, keeps the existing
/// behaviour of returning `cands[0]`; if it is reached during `extra`, keeps
/// the baseline choice.
pub fn choose_with_expansion(
    state: &crate::state::PlayerState,
    cands: &[usize],
    extra: &[usize],
    min_gain: f32,
    budgets: &[u8],
    limit: usize,
) -> usize {
    const HORSE: [usize; 11] = [0, 4, 8, 9, 13, 17, 18, 22, 26, 27, 33];
    let hand = state.tehai();
    let seen = state.tiles_seen_snapshot();
    let l = hand.iter().sum::<u8>() / 3;
    let unseen = 136. - seen.iter().map(|&c| f32::from(c)).sum::<f32>();
    let horse = 44. - HORSE.iter().map(|&t| f32::from(seen[t])).sum::<f32>();
    let mult = 1. + 2. * horse / unseen;
    let pons = state.pons().iter().map(|&t| vec![t; 3]);
    let fuuro = pons.chain(state.minkans().iter().map(|&t| vec![t; 4])).collect();
    let mut dp = HandDp {
        root: hand, seen: &seen, fuuro, ankans: state.ankans(), hazard: &HAZARD,
        loss: -2.12 * mult, win: 6. * mult, pon_rate: 0.8, unseen, memo: Default::default(), limit,
    };
    let budget = budgets.get(calc_all(&hand, l).max(0) as usize).copied().unwrap_or(0);
    let draws = (state.tiles_left_value() as usize / 4).min(MAX_DRAWS);
    let mut base_best = (f32::MIN, cands[0]);
    for &d in cands {
        let mut h = hand;
        h[d] -= 1;
        let v = dp.eval(&h, l, &mut vec![], budget)[draws];
        if dp.memo.len() >= limit {
            return cands[0];
        }
        if v > base_best.0 {
            base_best = (v, d);
        }
    }
    let mut best = base_best;
    for &d in extra {
        if cands.contains(&d) {
            continue;
        }
        let mut h = hand;
        h[d] -= 1;
        let v = dp.eval(&h, l, &mut vec![], budget)[draws];
        if dp.memo.len() >= limit {
            return base_best.1;
        }
        if v > best.0 {
            best = (v, d);
        }
    }
    if best.0 - base_best.0 > min_gain {
        best.1
    } else {
        base_best.1
    }
}
