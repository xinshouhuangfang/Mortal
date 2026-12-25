use super::result::KyokuResult;
use crate::algo::shanten;
use crate::array::Simple2DArray;
use crate::consts::oracle_obs_shape;
use crate::mjai::{Event, EventExt};
use crate::state::PlayerState;
use crate::tile::Tile;
use crate::vec_ops::vec_add_assign;
use crate::{must_tile, t, tu8};
use std::convert::TryInto;
use std::{array, mem};

use anyhow::{Context, Result, bail, ensure};
use derivative::Derivative;
use ndarray::prelude::*;
use rand::prelude::*;
use rand_chacha::ChaCha12Rng;
use sha3::{Digest, Sha3_256};

///
/// Other than what is mentioned below, everything else is identical to Tenhou's
/// Rule.
///
/// 1. No triple-ron ryukyoku.
/// 2. Tenhou (the yaku) and chihou do not accumulate with other yakus; they are
///    always 1x yakuman.
#[derive(Debug, Default)]
pub struct Board {
    /// Counts from 0
    pub kyoku: u8,
    pub honba: u8,
    /// Does not effect the kyoku seed
    pub kyotaku: u8,
    /// [25000; 4]
    pub scores: [i32; 4],

    pub haipai: [[Tile; 13]; 4],
    /// Goes backward (pop)
    ///
    /// 本地规则：无宝牌（表宝/里宝）、无赤宝牌、无岭上自摸区。
    /// 发牌时每人 13 张，剩余 84 张全部进入 `yama` 作为牌山，杠后也从
    /// `yama` 末尾（pop）补牌
    pub yama: Vec<Tile>,
}

#[derive(Derivative)]
#[derivative(Default)]
pub struct BoardState {
    board: Board,
    // Absolute seat, with the oya of E1 always being 0
    oya: u8,
    player_states: [PlayerState; 4],

    has_hora: bool,
    kyoku_deltas: [i32; 4],
    /// Hand deltas before the horse multiplier, and kan deltas.
    pub hand_part: [i32; 4],
    pub kan_part: [i32; 4],

    // 本地规则：牌山 84 张（136 总牌 - 52 手牌）。发牌触发条件见 `step()`。
    #[derivative(Default(value = "84"))]
    tiles_left: u8,
    tsumo_actor: u8,
    kans: u8,

    /// 本地规则：杠点数延迟到和牌时结算（流局不支付）。
    kan_records: Vec<KanRecord>,
    /// 大明杠后的补牌机会：(杠者, 放杠者)。杠上开花由放杠者全额支付。
    rinshan: Option<(u8, u8)>,

    log: Vec<EventExt>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KanKind {
    Daiminkan,
    Kakan,
    Ankan,
}

#[derive(Debug, Clone, Copy)]
struct KanRecord {
    actor: u8,
    kind: KanKind,
    target: Option<u8>,
}

pub struct AgentContext<'a> {
    pub player_states: &'a [PlayerState; 4],
    pub log: &'a [EventExt],
}

#[derive(Clone, Copy)]
pub enum Poll {
    InGame,
    End,
}

impl Board {
    pub fn init_from_seed(&mut self, game_seed: (u64, u64)) {
        let (nonce, key) = game_seed;
        let kyoku_seed = Sha3_256::new()
            .chain_update(nonce.to_le_bytes())
            .chain_update(key.to_le_bytes())
            .chain_update([self.kyoku, self.honba])
            .finalize()
            .into();
        let mut rng = ChaCha12Rng::from_seed(kyoku_seed);
        let mut seq = UNSHUFFLED;
        seq.shuffle(&mut rng);

        self.haipai = array::from_fn(|i| seq[i * 13..(i + 1) * 13].try_into().unwrap());
        let mut idx = 13 * 4;
        // 剩余 84 张全部进入牌山 `yama`。
        self.yama = seq[idx..].to_vec();
        idx += self.yama.len();
        assert_eq!(idx, seq.len());
    }

    pub fn into_state(self) -> BoardState {
        let oya = self.kyoku % 4;

        BoardState {
            board: self,
            oya,
            player_states: array::from_fn(|i| PlayerState::new(i as u8)),
            ..Default::default()
        }
    }
}

impl BoardState {
    /// Returns iff any player on the board can act or the kyoku has ended.
    pub fn poll(&mut self, mut reactions: [EventExt; 4]) -> Result<Poll> {
        loop {
            let poll = self.step(&reactions)?;
            match poll {
                Poll::InGame => {
                    if self.player_states.iter().any(|c| c.last_cans().can_act()) {
                        return Ok(poll);
                    }
                }
                Poll::End => {
                    self.add_log_no_meta(Event::EndKyoku);
                    vec_add_assign(&mut self.board.scores, &self.kyoku_deltas);
                    return Ok(poll);
                }
            };
            reactions = Default::default();
        }
    }

    #[inline]
    pub fn agent_context(&self) -> AgentContext<'_> {
        AgentContext {
            player_states: &self.player_states,
            log: &self.log,
        }
    }

    #[inline]
    pub const fn end(&self) -> KyokuResult {
        KyokuResult {
            kyoku: self.board.kyoku,
            has_hora: self.has_hora,
            kyotaku_left: self.board.kyotaku,
            scores: self.board.scores,
        }
    }

    #[inline]
    pub fn take_log(&mut self) -> Vec<EventExt> {
        mem::take(&mut self.log)
    }

    #[inline]
    fn add_log(&mut self, ev: EventExt) {
        self.log.push(ev);
    }

    #[inline]
    fn add_log_no_meta(&mut self, ev: Event) {
        self.log.push(EventExt::no_meta(ev));
    }

    #[inline]
    fn broadcast(&mut self, ev: &Event) {
        for s in &mut self.player_states {
            s.update(ev).expect("fatal internal bug in BoardState");
        }
    }

    fn haipai(&mut self) -> Result<()> {
        let bakaze = must_tile!(tu8!(E) + self.board.kyoku / 4);
        let start_kyoku = Event::StartKyoku {
            bakaze,
            kyoku: self.oya + 1,
            honba: self.board.honba,
            kyotaku: self.board.kyotaku,
            oya: self.oya,
            scores: self.board.scores,
            tehais: self.board.haipai,
        };
        self.broadcast(&start_kyoku);
        self.add_log_no_meta(start_kyoku);

        let tile = self
            .board
            .yama
            .pop()
            .context("invalid yama: empty at init")?;
        self.tiles_left -= 1;
        let first_tsumo = Event::Tsumo {
            actor: self.oya,
            pai: tile,
        };
        self.broadcast(&first_tsumo);
        self.add_log_no_meta(first_tsumo);

        Ok(())
    }

    fn exhaustive_ryukyoku(&mut self) {
        let deltas = [0; 4];

        vec_add_assign(&mut self.kyoku_deltas, &deltas);
        let ryukyoku = Event::Ryukyoku {
            deltas: Some(deltas),
        };
        self.add_log_no_meta(ryukyoku);
        // no need to broadcast
    }

    fn handle_hora(
        &mut self,
        single_actor: u8,
        single_target: u8,
        reactions: &[EventExt; 4],
    ) -> Result<()> {
        self.has_hora = true;

        let is_ron = single_actor != single_target;
        self.board.kyotaku = 0; // Unlike honba, kyotaku in self will be cleared

        // 抢杠：被抢的加杠不成立，因此不支付这次杠点数。
        if is_ron {
            if let Some(last) = self.kan_records.last() {
                if last.kind == KanKind::Kakan && last.actor == single_target {
                    self.kan_records.pop();
                }
            }
        }

        let points = reactions
            .iter()
            .map(|ev| match ev.event {
                Event::Hora { actor, .. } => {
                    let point =
                        self.player_states[actor as usize].agari_points(is_ron);
                    Some(point).transpose()
                }
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;

        let point = points[single_actor as usize].unwrap();

        // 本地规则：买马。和牌后从牌山底部（最后才会被摸到的两张）取最多
        // 两张牌，每张命中马牌使收益倍数 +1。
        let horses: Vec<Tile> = self.board.yama.iter().take(2).copied().collect();
        let hits = horses.iter().filter(|&&t| is_horse(t)).count() as i32;
        let multiplier = 1 + hits;
        log::debug!(
            "horses={horses:?} hits={hits} multiplier={multiplier} tiles_left={}",
            self.tiles_left,
        );

        let total = point.tsumo_total() * multiplier;
        let mut deltas = [0; 4];
        if is_ron {
            // 抢杠：唯一非自摸和牌，全部由被抢杠者支付。
            deltas[single_actor as usize] += total;
            deltas[single_target as usize] -= total;
        } else if let Some((kan_actor, payer)) = self.rinshan {
            if kan_actor == single_actor {
                // 杠上开花：全部由放杠者支付。
                deltas[single_actor as usize] += total;
                deltas[payer as usize] -= total;
            } else {
                deltas.fill(-point.tsumo_ko * multiplier);
                deltas[single_actor as usize] = total;
            }
        } else {
            deltas.fill(-point.tsumo_ko * multiplier);
            deltas[single_actor as usize] = total;
        }

        self.hand_part = deltas.map(|d| d / multiplier);
        let before_kan = deltas;
        // 杠点数（固定，不乘买马），仅和牌时结算。
        for rec in &self.kan_records {
            match rec.kind {
                KanKind::Daiminkan => {
                    if let Some(t) = rec.target {
                        deltas[t as usize] -= 3;
                        deltas[rec.actor as usize] += 3;
                    }
                }
                KanKind::Kakan => {
                    for p in 0..4 {
                        if p != rec.actor as usize {
                            deltas[p] -= 1;
                        }
                    }
                    deltas[rec.actor as usize] += 3;
                }
                KanKind::Ankan => {
                    for p in 0..4 {
                        if p != rec.actor as usize {
                            deltas[p] -= 2;
                        }
                    }
                    deltas[rec.actor as usize] += 6;
                }
            }
        }

        self.kan_part = array::from_fn(|i| deltas[i] - before_kan[i]);
        vec_add_assign(&mut self.kyoku_deltas, &deltas);

        let hora = Event::Hora {
            actor: single_actor,
            target: single_target,
            deltas: Some(deltas),
            ura_markers: Some(vec![]),
        };
        self.add_log_no_meta(hora);
        // No need to broadcast

        Ok(())
    }

    fn step(&mut self, reactions: &[EventExt; 4]) -> Result<Poll> {
        // 本地规则：开局牌山 84 张，`tiles_left` 初始为 84 时首先发牌。
        if self.tiles_left == 84 {
            self.haipai()?;
            return Ok(Poll::InGame);
        }

        // Validate reactions
        for (actor, ev) in reactions.iter().enumerate() {
            self.player_states[actor]
                .validate_reaction(&ev.event)
                .with_context(|| {
                    format!(
                        "invalid action: {ev:?}\nstate:\n{}",
                        self.player_states[actor].brief_info(),
                    )
                })?;
        }

        let ev = reactions
            .iter()
            .min_by_key(|ev| match ev.event {
                Event::Hora { .. } => 0,
                Event::Daiminkan { .. } | Event::Pon { .. } => 1,
                Event::None => 3,
                _ => 2,
            })
            .unwrap(); // Unwrap is safe because it is proven non-empty

        if matches!(
            ev.event,
            Event::Dahai { .. }
                | Event::Pon { .. }
                | Event::Daiminkan { .. }
                | Event::Kakan { .. }
                | Event::Ankan { .. }
        ) {
            self.rinshan = None;
        }

        match ev.event {
            Event::None => {
                if self.tiles_left == 0 {
                    self.exhaustive_ryukyoku();
                    return Ok(Poll::End);
                }
                // 本地规则：无岭上自摸区，摸牌（含杠后补牌）始终从牌山
                // `yama` 末尾 pop。
                let tile = self.board.yama.pop().with_context(|| {
                    format!("tiles left > 0 ({}) but yama is empty", self.tiles_left)
                })?;
                self.tiles_left -= 1;
                let tsumo = Event::Tsumo {
                    actor: self.tsumo_actor,
                    pai: tile,
                };

                self.broadcast(&tsumo);
                self.add_log_no_meta(tsumo);
            }

            Event::Dahai { actor, pai:_, .. } => {
                self.broadcast(&ev.event);
                self.add_log(ev.clone());
                self.tsumo_actor = (actor + 1) % 4;
            }

            Event::Pon { .. } => {
                self.broadcast(&ev.event);
                self.add_log(ev.clone());
            }

            Event::Ankan { actor, .. } => {
                self.broadcast(&ev.event);
                self.add_log(ev.clone());
                self.tsumo_actor = actor;
                self.kans += 1;
                self.kan_records.push(KanRecord {
                    actor,
                    kind: KanKind::Ankan,
                    target: None,
                });
            }

            Event::Daiminkan { actor, target, .. } => {
                self.broadcast(&ev.event);
                self.add_log(ev.clone());
                self.tsumo_actor = actor;
                self.kans += 1;
                self.kan_records.push(KanRecord {
                    actor,
                    kind: KanKind::Daiminkan,
                    target: Some(target),
                });
                self.rinshan = Some((actor, target));
            }

            Event::Kakan { actor, .. } => {
                self.broadcast(&ev.event);
                self.add_log(ev.clone());
                self.tsumo_actor = actor;
                self.kans += 1;
                self.kan_records.push(KanRecord {
                    actor,
                    kind: KanKind::Kakan,
                    target: None,
                });
            }

            Event::Hora { actor, target, .. } => {
                self.handle_hora(actor, target, reactions)?;
                return Ok(Poll::End);
            }

            _ => {
                bail!("unexpected event: {:?}", ev.event);
            }
        };

        Ok(Poll::InGame)
    }

    pub fn encode_oracle_obs(&self, perspective: u8, version: u32) -> Array2<f32> {
        let shape = oracle_obs_shape(version);
        let mut arr = Simple2DArray::<34, f32>::new(shape.0);
        let mut idx = 0;

        self.player_states
            .iter()
            .cycle()
            .skip(perspective as usize + 1)
            .take(3)
            .for_each(|state| {
                state
                    .tehai()
                    .iter()
                    .enumerate()
                    .filter(|&(_, &count)| count > 0)
                    .for_each(|(tile_id, &count)| {
                        arr.assign_rows(idx, tile_id, count as usize, 1.);
                    });
                idx += 4;

                state
                    .akas_in_hand()
                    .iter()
                    .enumerate()
                    .filter(|&(_, &has_it)| has_it)
                    .for_each(|(i, _)| arr.fill(idx + i, 1.));
                idx += 3;

                let n = state.shanten() as usize;
                arr.fill(idx + n, 1.);
                idx += 7;

                let v = n as f32 / 6.;
                arr.fill(idx, v);
                idx += 1;

                state
                    .waits()
                    .iter()
                    .enumerate()
                    .filter(|&(_, &c)| c)
                    .for_each(|(t, _)| arr.assign(idx, t, 1.));
                idx += 1;

                if state.at_furiten() {
                    arr.fill(idx, 1.);
                }
                idx += 1;
            });

        let mut encode_tile = |idx: usize, tile: Tile| {
            let tile_id = tile.as_usize();
            arr.assign(idx, tile_id, 1.);
            if tile.is_aka() {
                arr.fill(idx + 1, 1.);
            }
        };

        self.board
            .yama
            .iter()
            .copied()
            .rev()
            .take(self.tiles_left as usize)
            .for_each(|tile| {
                encode_tile(idx, tile);
                idx += 2;
            });
        idx += (69 - self.tiles_left as usize) * 2;

        assert_eq!(idx, shape.0);
        arr.build()
    }
}

/// Rebuilds the board at the end of `log` (which must end with a tsumo of
/// `hero` or a discard they can pon) with the information hidden from `hero` resampled.
///
/// Opponents' concealed tiles are drawn from the unseen tiles and then moved
/// towards shanten numbers from `table`; the rest is a reshuffled wall.
pub fn determinize(
    log: &[Event],
    hero: u8,
    table: &[f32],
    rng: &mut ChaCha12Rng,
) -> Result<BoardState> {
    let Event::StartKyoku { tehais, .. } = &log[0] else {
        bail!("log must start with start_kyoku");
    };
    let mut hands: [Vec<Tile>; 4] = array::from_fn(|i| tehais[i].to_vec());
    // Per seat: tiles leaving the hand by tedashi/meld with their deadlines.
    let mut used: [Vec<(usize, Tile)>; 4] = Default::default();
    let mut free_draws: [Vec<usize>; 4] = Default::default();
    let mut draws: Vec<(usize, u8, Tile)> = vec![];
    let mut forced: Vec<Option<Tile>> = vec![None; log.len()];
    let mut last_draw: [Option<usize>; 4] = [None; 4];

    fn take(hand: &mut Vec<Tile>, t: Tile) -> Result<()> {
        let p = hand.iter().position(|&x| x == t).context("tile not in hand")?;
        hand.swap_remove(p);
        Ok(())
    }

    for (i, ev) in log.iter().enumerate().skip(1) {
        let gone: Vec<Tile> = match *ev {
            Event::Tsumo { actor, pai } => {
                hands[actor as usize].push(pai);
                draws.push((i, actor, pai));
                last_draw[actor as usize] = Some(i);
                continue;
            }
            Event::Dahai { actor, pai, tsumogiri } => {
                let a = actor as usize;
                take(&mut hands[a], pai)?;
                if tsumogiri {
                    forced[last_draw[a].context("tsumogiri without draw")?] = Some(pai);
                } else {
                    used[a].push((i, pai));
                }
                continue;
            }
            Event::Pon { consumed, .. } => consumed.to_vec(),
            Event::Daiminkan { consumed, .. } => consumed.to_vec(),
            Event::Kakan { pai, .. } => vec![pai],
            Event::Ankan { consumed, .. } => consumed.to_vec(),
            _ => bail!("unexpected event in prefix: {ev:?}"),
        };
        let a = ev.actor().context("no actor")? as usize;
        for t in gone {
            take(&mut hands[a], t)?;
            used[a].push((i, t));
        }
    }
    for &(i, a, _) in &draws {
        if forced[i].is_none() {
            free_draws[a as usize].push(i);
        }
    }

    // Unseen pool: everything minus all tiles accounted for in the log.
    let mut left = [4_i32; 34];
    for h in tehais.iter() {
        for t in h {
            left[t.as_usize()] -= 1;
        }
    }
    for &(_, _, t) in &draws {
        left[t.as_usize()] -= 1;
    }
    let mut pool: Vec<Tile> = vec![];
    for (id, &c) in left.iter().enumerate() {
        ensure!(c >= 0, "bad tile count");
        for _ in 0..c {
            pool.push(must_tile!(id));
        }
    }
    for p in 0..4 {
        if p != hero as usize {
            pool.extend(&hands[p]);
        }
    }
    pool.shuffle(rng);
    for p in 0..4 {
        if p != hero as usize {
            for t in &mut hands[p] {
                *t = pool.pop().context("pool exhausted")?;
            }
        }
    }

    // Move opponents' hands towards shanten numbers drawn from `table`, which
    // is indexed by [melds][discards][shanten] with shape (5, 25, 7).
    if !pool.is_empty() {
        for p in 0..4 {
            if p == hero as usize {
                continue;
            }
            let len = hands[p].len();
            let melds = (13 - len) / 3;
            let discards = log
                .iter()
                .filter(|e| matches!(e, Event::Dahai { actor, .. } if *actor as usize == p))
                .count()
                .min(24);
            let row = &table[(melds * 25 + discards) * 7..][..7];
            let mut x = rng.random::<f32>() * row.iter().sum::<f32>();
            let mut target = 6_i8;
            for (s, &w) in row.iter().enumerate() {
                if x < w {
                    target = s as i8;
                    break;
                }
                x -= w;
            }
            let mut counts = [0_u8; 34];
            for t in &hands[p] {
                counts[t.as_usize()] += 1;
            }
            let len_div3 = (len / 3) as u8;
            let mut cur = shanten::calc_all(&counts, len_div3);
            for _ in 0..4000 {
                if cur == target {
                    break;
                }
                let i = rng.random_range(0..len);
                let j = rng.random_range(0..pool.len());
                let (a, b) = (hands[p][i], pool[j]);
                counts[a.as_usize()] -= 1;
                counts[b.as_usize()] += 1;
                let next = shanten::calc_all(&counts, len_div3);
                if (next - target).abs() <= (cur - target).abs() {
                    cur = next;
                    hands[p][i] = b;
                    pool[j] = a;
                } else {
                    counts[a.as_usize()] += 1;
                    counts[b.as_usize()] -= 1;
                }
            }
        }
        pool.shuffle(rng);
    }

    // Lay out opponents' starting hands and draws so the public log is legal.
    let mut haipai = *tehais;
    for p in 0..4 {
        if p == hero as usize {
            continue;
        }
        let mut rest = hands[p].clone();
        rest.shuffle(rng);
        let mut queue: Vec<Tile> = used[p].iter().map(|&(_, t)| t).collect();
        queue.extend(rest);
        ensure!(queue.len() == 13 + free_draws[p].len(), "layout size mismatch");
        haipai[p].copy_from_slice(&queue[..13]);
        for (&slot, &t) in free_draws[p].iter().zip(&queue[13..]) {
            forced[slot] = Some(t);
        }
    }
    let mut yama = pool;
    for &(i, a, t) in draws.iter().rev() {
        yama.push(if a == hero { t } else { forced[i].context("unfilled draw")? });
    }
    ensure!(yama.len() == 84, "bad yama size {}", yama.len());

    let mut state = Board {
        scores: [25000; 4],
        haipai,
        yama,
        ..Default::default()
    }
    .into_state();
    state.step(&Default::default())?;
    for ev in &log[2..] {
        let mut reactions: [EventExt; 4] = Default::default();
        if !matches!(ev, Event::Tsumo { .. }) {
            reactions[ev.actor().context("no actor")? as usize] = EventExt::no_meta(ev.clone());
        }
        ensure!(matches!(state.step(&reactions)?, Poll::InGame), "ended early");
    }
    let cans = state.player_states[hero as usize].last_cans();
    ensure!(cans.can_discard || cans.can_pon, "hero can neither discard nor pon");
    state.log.clear();
    Ok(state)
}

/// 本地规则买马命中牌：1/5/9 万、1/5/9 筒、1/5/9 条、红中、东风。
fn is_horse(tile: Tile) -> bool {
    matches!(
        tile.as_usize(),
        0 | 4 | 8 | 9 | 13 | 17 | 18 | 22 | 26 | 27 | 33
    )
}

#[rustfmt::skip]
const UNSHUFFLED: [Tile; 136] = [
    t!(1m),  t!(1m), t!(1m), t!(1m),
    t!(2m),  t!(2m), t!(2m), t!(2m),
    t!(3m),  t!(3m), t!(3m), t!(3m),
    t!(4m),  t!(4m), t!(4m), t!(4m),
    t!(5m), t!(5m), t!(5m), t!(5m),
    t!(6m),  t!(6m), t!(6m), t!(6m),
    t!(7m),  t!(7m), t!(7m), t!(7m),
    t!(8m),  t!(8m), t!(8m), t!(8m),
    t!(9m),  t!(9m), t!(9m), t!(9m),

    t!(1p),  t!(1p), t!(1p), t!(1p),
    t!(2p),  t!(2p), t!(2p), t!(2p),
    t!(3p),  t!(3p), t!(3p), t!(3p),
    t!(4p),  t!(4p), t!(4p), t!(4p),
    t!(5p), t!(5p), t!(5p), t!(5p),
    t!(6p),  t!(6p), t!(6p), t!(6p),
    t!(7p),  t!(7p), t!(7p), t!(7p),
    t!(8p),  t!(8p), t!(8p), t!(8p),
    t!(9p),  t!(9p), t!(9p), t!(9p),

    t!(1s),  t!(1s), t!(1s), t!(1s),
    t!(2s),  t!(2s), t!(2s), t!(2s),
    t!(3s),  t!(3s), t!(3s), t!(3s),
    t!(4s),  t!(4s), t!(4s), t!(4s),
    t!(5s), t!(5s), t!(5s), t!(5s),
    t!(6s),  t!(6s), t!(6s), t!(6s),
    t!(7s),  t!(7s), t!(7s), t!(7s),
    t!(8s),  t!(8s), t!(8s), t!(8s),
    t!(9s),  t!(9s), t!(9s), t!(9s),

    t!(E), t!(E), t!(E), t!(E),
    t!(S), t!(S), t!(S), t!(S),
    t!(W), t!(W), t!(W), t!(W),
    t!(N), t!(N), t!(N), t!(N),
    t!(P), t!(P), t!(P), t!(P),
    t!(F), t!(F), t!(F), t!(F),
    t!(C), t!(C), t!(C), t!(C),
];
