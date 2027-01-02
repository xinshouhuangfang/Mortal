use super::{BatchAgent, InvisibleState};
use crate::consts::ACTION_SPACE;
use crate::mjai::{Event, EventExt, Metadata};
use crate::state::PlayerState;
use crate::{must_tile};
use std::mem;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use crossbeam::sync::WaitGroup;
use ndarray::prelude::*;
use numpy::{PyArray1, PyArray2};
use parking_lot::Mutex;
use pyo3::intern;
use pyo3::prelude::*;

pub struct MortalBatchAgent {
    engine: PyObject,
    is_oracle: bool,
    version: u32,
    enable_quick_eval: bool,
    /// (budgets, node limit) of the hand DP guard.
    hand_dp: Option<(Vec<u8>, usize)>,
    enable_search: bool,
    name: String,
    player_ids: Vec<u8>,

    actions: Vec<usize>,
    q_values: Vec<[f32; ACTION_SPACE]>,
    masks_recv: Vec<[bool; ACTION_SPACE]>,
    is_greedy: Vec<bool>,
    last_eval_elapsed: Duration,
    last_batch_size: usize,

    evaluated: bool,
    quick_eval_reactions: Vec<Option<Event>>,

    wg: WaitGroup,
    sync_fields: Arc<Mutex<SyncFields>>,
}

struct SyncFields {
    states: Vec<Array2<f32>>,
    invisible_states: Vec<Array2<f32>>,
    masks: Vec<Array1<bool>>,
    scenes: Vec<Option<PlayerState>>,
    action_idxs: Vec<usize>,
    kan_action_idxs: Vec<Option<usize>>,
}

impl MortalBatchAgent {
    pub fn new(engine: PyObject, player_ids: &[u8]) -> Result<Self> {
        ensure!(player_ids.iter().all(|&id| matches!(id, 0..=3)));

        let (name, is_oracle, version, enable_quick_eval, hand_dp, enable_search) =
            Python::with_gil(|py| {
                let obj = engine.bind_borrowed(py);
                ensure!(
                    obj.getattr("react_batch")?.is_callable(),
                    "missing method react_batch",
                );

                let name = obj.getattr("name")?.extract()?;
                let is_oracle = obj.getattr("is_oracle")?.extract()?;
                let version = obj.getattr("version")?.extract()?;
                let enable_quick_eval = obj.getattr("enable_quick_eval")?.extract()?;
                let hand_dp = match obj.getattr_opt("hand_dp")? {
                    Some(v) => v.extract()?,
                    None => None,
                };
                let enable_search = match obj.getattr_opt("enable_search")? {
                    Some(v) => v.extract()?,
                    None => false,
                };
                Ok((name, is_oracle, version, enable_quick_eval, hand_dp, enable_search))
            })?;

        let size = player_ids.len();
        let quick_eval_reactions = if enable_quick_eval {
            vec![None; size]
        } else {
            vec![]
        };
        let sync_fields = Arc::new(Mutex::new(SyncFields {
            states: vec![],
            invisible_states: vec![],
            masks: vec![],
            scenes: vec![],
            action_idxs: vec![0; size],
            kan_action_idxs: vec![None; size],
        }));

        Ok(Self {
            engine,
            is_oracle,
            version,
            enable_quick_eval,
            hand_dp,
            enable_search,
            name,
            player_ids: player_ids.to_vec(),

            actions: vec![],
            q_values: vec![],
            masks_recv: vec![],
            is_greedy: vec![],
            last_eval_elapsed: Duration::ZERO,
            last_batch_size: 0,

            evaluated: false,
            quick_eval_reactions,

            wg: WaitGroup::new(),
            sync_fields,
        })
    }

    fn evaluate(&mut self) -> Result<()> {
        // Wait for all feature encodings to complete.
        mem::take(&mut self.wg).wait();
        let mut sync_fields = self.sync_fields.lock();

        if sync_fields.states.is_empty() {
            return Ok(());
        }

        let start = Instant::now();
        self.last_batch_size = sync_fields.states.len();

        (self.actions, self.q_values, self.masks_recv, self.is_greedy) = Python::with_gil(|py| {
            let states: Vec<_> = sync_fields
                .states
                .drain(..)
                .map(|v| PyArray2::from_owned_array(py, v))
                .collect();
            let masks: Vec<_> = sync_fields
                .masks
                .drain(..)
                .map(|v| PyArray1::from_owned_array(py, v))
                .collect();
            let invisible_states: Option<Vec<_>> = self.is_oracle.then(|| {
                sync_fields
                    .invisible_states
                    .drain(..)
                    .map(|v| PyArray2::from_owned_array(py, v))
                    .collect()
            });

            let args = (states, masks, invisible_states);
            self.engine
                .bind_borrowed(py)
                .call_method1(intern!(py, "react_batch"), args)
                .context("failed to execute `react_batch` on Python engine")?
                .extract()
                .context("failed to extract to Rust type")
        })?;

        let scenes = mem::take(&mut sync_fields.scenes);
        if let Some((budgets, limit)) = &self.hand_dp {
            use rayon::prelude::*;
            let (q, m, greedy) = (&self.q_values, &self.masks_recv, &self.is_greedy);
            self.actions.par_iter_mut().enumerate().for_each(|(i, action)| {
                let Some(state) = &scenes[i] else { return };
                if !greedy[i] {
                    return;
                }
                if (*action == 41 || *action == 45)
                    && state.last_cans().can_pon
                    && !state.last_cans().can_discard
                {
                    *action = crate::algo::hand_dp::choose_pon(
                        state, *action, budgets, *limit,
                    );
                    return;
                }
                if *action >= 34 || m[i][34..].iter().any(|&x| x) {
                    return;
                }
                // Same candidate rule as the training-free test: the chosen
                // discard and up to three alternatives with probability >= 1%.
                let mut cands: Vec<_> =
                    (0..34).filter(|&t| t != *action && q[i][t] >= 0.01).collect();
                let hand = state.tehai();
                let l = hand.iter().sum::<u8>() / 3;
                let root_sh = crate::algo::shanten::calc_all(&hand, l);
                if cands.is_empty() {
                    // A saturated policy would otherwise bypass the DP guard
                    // completely. For 1-shanten hands still let the DP compare
                    // every discard that keeps the hand at 1-shanten.
                    if root_sh == 1 {
                        let mut keep = vec![*action];
                        for t in 0..34 {
                            if t == *action || hand[t] == 0 {
                                continue;
                            }
                            let mut h = hand;
                            h[t] -= 1;
                            if crate::algo::shanten::calc_all(&h, l) == 1 {
                                keep.push(t);
                            }
                        }
                        if keep.len() > 1 {
                            *action = crate::algo::hand_dp::choose(
                                state, &keep, budgets, *limit,
                            );
                        }
                    }
                } else {
                    cands.sort_by(|&a, &b| q[i][b].total_cmp(&q[i][a]));
                    cands.truncate(3);
                    // For 1-shanten hands also evaluate the other discards that keep
                    // the hand at the same shanten; a replacement needs a clear DP
                    // margin (0.25 expected-score units) over the usual candidates.
                    let mut extra = Vec::new();
                    if root_sh == 1 {
                        for t in 0..34 {
                            if t == *action || hand[t] == 0 || cands.contains(&t) {
                                continue;
                            }
                            let mut h = hand;
                            h[t] -= 1;
                            if crate::algo::shanten::calc_all(&h, l) == 1 {
                                extra.push(t);
                            }
                        }
                    }
                    cands.insert(0, *action);
                    *action = if extra.is_empty() {
                        crate::algo::hand_dp::choose(state, &cands, budgets, *limit)
                    } else {
                        crate::algo::hand_dp::choose_with_expansion(
                            state, &cands, &extra, 0.25, budgets, *limit,
                        )
                    };
                }
                *action = crate::algo::hand_dp::toitoi_tie_break(state, *action);
            });
        }

        self.last_eval_elapsed = Instant::now()
            .checked_duration_since(start)
            .unwrap_or(Duration::ZERO);

        Ok(())
    }

    /// Lets an engine with `enable_search` reconsider a discard after a draw, or a
    /// pon or pass on another player's discard.
    fn search_action(
        &self,
        action: usize,
        action_idx: usize,
        actor: u8,
        state: &PlayerState,
        log: &[EventExt],
    ) -> Result<usize> {
        let searchable = match log.last().map(|ev| &ev.event) {
            Some(&Event::Tsumo { actor: a, .. }) => a == actor && action < 34,
            Some(Event::Pon { actor: a, .. }) => *a == actor && action < 34,
            Some(Event::Dahai { .. }) => {
                state.last_cans().can_pon && matches!(action, 41 | 45)
            }
            _ => false,
        };
        if !self.enable_search || !searchable {
            return Ok(action);
        }
        let lines = log
            .iter()
            .map(|ev| Ok(serde_json::to_string(&ev.event)?))
            .collect::<Result<Vec<_>>>()?;
        let args = (lines, actor, action, self.q_values[action_idx].to_vec());
        Python::with_gil(|py| {
            self.engine
                .bind_borrowed(py)
                .call_method1(intern!(py, "search_action"), args)
                .context("failed to execute `search_action` on Python engine")?
                .extract()
                .context("failed to extract to Rust type")
        })
    }

    fn gen_meta(&self, state: &PlayerState, action_idx: usize) -> Metadata {
        let q_values = self.q_values[action_idx];
        let masks = self.masks_recv[action_idx];
        let is_greedy = self.is_greedy[action_idx];

        let mut mask_bits = 0;
        let q_values_compact = q_values
            .into_iter()
            .zip(masks)
            .enumerate()
            .filter(|&(_, (_, m))| m)
            .map(|(i, (q, _))| {
                mask_bits |= 0b1 << i;
                q
            })
            .collect();

        Metadata {
            q_values: Some(q_values_compact),
            mask_bits: Some(mask_bits),
            is_greedy: Some(is_greedy),
            shanten: Some(state.shanten()),
            at_furiten: Some(state.at_furiten()),
            ..Default::default()
        }
    }
}

impl BatchAgent for MortalBatchAgent {
    #[inline]
    fn name(&self) -> String {
        self.name.clone()
    }

    #[inline]
    fn oracle_obs_version(&self) -> Option<u32> {
        self.is_oracle.then_some(self.version)
    }

    #[inline]
    fn is_deferred(&self) -> bool {
        true
    }

    fn flush_batch(&mut self) -> Result<()> {
        if !self.evaluated {
            self.evaluate()?;
            self.evaluated = true;
        }
        Ok(())
    }

    fn set_scene(
        &mut self,
        index: usize,
        events: &[EventExt],
        state: &PlayerState,
        invisible_state: Option<InvisibleState>,
    ) -> Result<()> {
        self.evaluated = false;
        let cans = state.last_cans();

        if self.enable_quick_eval
            && cans.can_discard
            && !cans.can_riichi
            && !cans.can_tsumo_agari
            && !cans.can_ankan
            && !cans.can_kakan
            && !cans.can_ryukyoku
        {
            let candidates = state.discard_candidates_aka();
            let mut only_candidate = None;
            for (tile, &flag) in candidates.iter().enumerate() {
                if !flag {
                    continue;
                }
                match only_candidate.take() {
                    None => only_candidate = Some(tile),
                    Some(_) => break,
                }
            }

            if let Some(tile_id) = only_candidate {
                let actor = self.player_ids[index];
                let pai = must_tile!(tile_id);
                let tsumogiri = state.last_self_tsumo().is_some_and(|t| t == pai);
                let ev = Event::Dahai {
                    actor,
                    pai,
                    tsumogiri,
                };
                self.quick_eval_reactions[index] = Some(ev);
                return Ok(());
            }
        }

        let need_kan_select = if !cans.can_ankan && !cans.can_kakan {
            false
        } else if !self.enable_quick_eval {
            true
        } else {
            state.ankan_candidates().len() + state.kakan_candidates().len() > 1
        };

        let with_scene = self.hand_dp.is_some();
        // A pon can leave a complete concealed hand (3 melds + pair) under
        // these tsumo-only local rules; the mandatory discard then breaks it
        // into tenpai. Let the hand DP choose that discard too.
        let complete_after_pon = with_scene
            && matches!(
                events.last().map(|ev| &ev.event),
                Some(Event::Pon { actor, .. }) if *actor == self.player_ids[index]
            )
            && {
                let hand = state.tehai();
                let l = hand.iter().sum::<u8>() / 3;
                crate::algo::shanten::calc_all(&hand, l) == -1
            };
        let is_pon_scene = with_scene && cans.can_pon && !cans.can_discard;
        let version = self.version;
        let state = state.clone();
        let sync_fields = Arc::clone(&self.sync_fields);
        let wg = self.wg.clone();
        rayon::spawn(move || {
            let _wg = wg;

            // Encode features in parallel within the game batch to utilize
            // multiple cores, as this can be very CPU-intensive, especially for
            // the sp feature (since v4).
            let kan = need_kan_select.then(|| state.encode_obs(version, true));
            let (feature, mask) = state.encode_obs(version, false);

            let SyncFields {
                states,
                invisible_states,
                masks,
                scenes,
                action_idxs,
                kan_action_idxs,
            } = &mut *sync_fields.lock();
            if let Some((kan_feature, kan_mask)) = kan {
                kan_action_idxs[index] = Some(states.len());
                states.push(kan_feature);
                masks.push(kan_mask);
                scenes.push(None);
                if let Some(invisible_state) = invisible_state.clone() {
                    invisible_states.push(invisible_state);
                }
            }

            action_idxs[index] = states.len();
            states.push(feature);
            scenes.push(
                (with_scene
                    && (state.last_self_tsumo().is_some()
                        || complete_after_pon
                        || is_pon_scene))
                    .then(|| state.clone()),
            );
            masks.push(mask);
            if let Some(invisible_state) = invisible_state {
                invisible_states.push(invisible_state);
            }
        });

        Ok(())
    }

    fn get_reaction(
        &mut self,
        index: usize,
        log: &[EventExt],
        state: &PlayerState,
        _: Option<InvisibleState>,
    ) -> Result<EventExt> {
        if self.enable_quick_eval
            && let Some(ev) = self.quick_eval_reactions[index].take()
        {
            return Ok(EventExt::no_meta(ev));
        }

        if !self.evaluated {
            self.evaluate()?;
            self.evaluated = true;
        }
        let start = Instant::now();

        let mut sync_fields = self.sync_fields.lock();
        let action_idx = sync_fields.action_idxs[index];
        let kan_select_idx = sync_fields.kan_action_idxs[index].take();

        let actor = self.player_ids[index];
        let cans = state.last_cans();

        let action = self.search_action(self.actions[action_idx], action_idx, actor, state, log)?;

        let event = match action {
            0..=36 => {
                ensure!(
                    cans.can_discard,
                    "failed discard check: {}",
                    state.brief_info()
                );

                let pai = must_tile!(action);
                let tsumogiri = state.last_self_tsumo().is_some_and(|t| t == pai);
                Event::Dahai {
                    actor,
                    pai,
                    tsumogiri,
                }
            }

            41 => {
                ensure!(cans.can_pon, "failed pon check: {}", state.brief_info());

                let pai = state
                    .last_kawa_tile()
                    .context("invalid state: no last kawa tile")?;

                Event::Pon {
                    actor,
                    target: cans.target_actor,
                    pai,
                    consumed: [pai; 2],
                }
            }

            42 => {
                ensure!(
                    cans.can_daiminkan || cans.can_ankan || cans.can_kakan,
                    "failed kan check: {}",
                    state.brief_info()
                );

                let ankan_candidates = state.ankan_candidates();
                let kakan_candidates = state.kakan_candidates();

                let tile = if let Some(kan_idx) = kan_select_idx {
                    let tile = must_tile!(self.actions[kan_idx]);
                    ensure!(
                        ankan_candidates.contains(&tile) || kakan_candidates.contains(&tile),
                        "kan choice not in kan candidates: {}",
                        state.brief_info()
                    );
                    tile
                } else if cans.can_daiminkan {
                    state
                        .last_kawa_tile()
                        .context("invalid state: no last kawa tile")?
                } else if cans.can_ankan {
                    ankan_candidates[0]
                } else {
                    kakan_candidates[0]
                };

                if cans.can_daiminkan {
                    let consumed = [tile; 3];
                    Event::Daiminkan {
                        actor,
                        target: cans.target_actor,
                        pai: tile,
                        consumed,
                    }
                } else if cans.can_ankan && ankan_candidates.contains(&tile) {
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
                }
            }

            43 => {
                ensure!(
                    cans.can_agari(),
                    "failed hora check: {}",
                    state.brief_info(),
                );

                Event::Hora {
                    actor,
                    target: cans.target_actor,
                    deltas: None,
                    ura_markers: None,
                }
            }

            // 45
            _ => Event::None,
        };

        let mut meta = self.gen_meta(state, action_idx);
        let eval_time_ns = Instant::now()
            .checked_duration_since(start)
            .unwrap_or(Duration::ZERO)
            .saturating_add(self.last_eval_elapsed)
            .as_nanos()
            .try_into()
            .unwrap_or(u64::MAX);

        meta.eval_time_ns = Some(eval_time_ns);
        meta.batch_size = Some(self.last_batch_size);
        meta.kan_select = kan_select_idx.map(|kan_idx| Box::new(self.gen_meta(state, kan_idx)));

        Ok(EventExt {
            event,
            meta: Some(meta),
        })
    }
}
