use super::board::{BoardState, Poll, determinize};
use super::game::{BatchGame, Index};
use super::result::GameResult;
use crate::agent::{BatchAgent, HumanAgent, new_py_agent};
use crate::agent::heuristic_v2::{V2Variant, choose_event_variant as choose_heuristic_v2_event};
use crate::mjai::{Event, EventExt};
use crate::must_tile;
use std::fs::{self, File};
use std::io;
use std::iter;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Result, bail, ensure};
use flate2::Compression;
use flate2::read::GzEncoder;
use indicatif::{ParallelProgressIterator, ProgressBar, ProgressStyle};
use pyo3::prelude::*;
use rand::prelude::*;
use rand_chacha::ChaCha12Rng;
use rayon::prelude::*;

/// Pure Rust v2-vs-v2 game played on a determinized board prefix.
/// Mirrors the normal arena loop, but has no stateful agents or logs, so it
/// can run in parallel per rollout sample.
fn simulate_heuristic_v2_game(
    mut board: BoardState,
    mut reactions: [EventExt; 4],
    hero: u8,
    hero_variant: V2Variant,
    other_variant: V2Variant,
) -> Result<(i32, i32)> {
    loop {
        match board.poll(reactions)? {
            Poll::InGame => {
                let mut next: [EventExt; 4] = Default::default();
                let ctx = board.agent_context();
                for (seat, state) in ctx.player_states.iter().enumerate() {
                    if state.last_cans().can_act() {
                        let variant = if seat as u8 == hero {
                            hero_variant
                        } else {
                            other_variant
                        };
                        next[seat] = choose_heuristic_v2_event(state, seat as u8, variant)?;
                    }
                }
                reactions = next;
            }
            Poll::End => break,
        }
    }
    Ok((board.hand_part[hero as usize], board.kan_part[hero as usize]))
}

#[pyclass]
#[derive(Clone, Default)]
pub struct OneVsThree {
    pub disable_progress_bar: bool,
    pub log_dir: Option<String>,
}

#[pymethods]
impl OneVsThree {
    #[new]
    #[pyo3(signature = (*, disable_progress_bar=false, log_dir=None))]
    const fn new(disable_progress_bar: bool, log_dir: Option<String>) -> Self {
        Self {
            disable_progress_bar,
            log_dir,
        }
    }

    /// Same as `py_vs_py` but returns the per-game net score deltas
    /// (final score - 25000) of each seat instead of the (structurally zero
    /// under the local single-kyoku rules) challenger total.
    pub fn py_vs_py_detail(
        &self,
        challenger: PyObject,
        champion: PyObject,
        seed_start: (u64, u64),
        seed_count: u64,
        py: Python<'_>,
    ) -> Result<Vec<[i32; 4]>> {
        py.allow_threads(move || {
            let results = self.run_batch(
                |player_ids| new_py_agent(challenger, player_ids),
                |player_ids| new_py_agent(champion, player_ids),
                seed_start,
                seed_count,
            )?;

            Ok(results
                .iter()
                .map(|r| r.scores.map(|s| s - 25000))
                .collect())
        })
    }

    /// Same as `py_vs_py_detail` but also returns the winner seat per game
    /// (`None` for a draw). Deltas can be positive for non-winners because of
    /// delayed kan payments, so use this for win-rate statistics.
    pub fn py_vs_py_result(
        &self,
        challenger: PyObject,
        champion: PyObject,
        seed_start: (u64, u64),
        seed_count: u64,
        py: Python<'_>,
    ) -> Result<Vec<(Option<u8>, [i32; 4])>> {
        py.allow_threads(move || {
            let results = self.run_batch(
                |player_ids| new_py_agent(challenger, player_ids),
                |player_ids| new_py_agent(champion, player_ids),
                seed_start,
                seed_count,
            )?;
            Ok(results
                .iter()
                .map(|r| (r.winner, r.scores.map(|s| s - 25000)))
                .collect())
        })
    }

    /// All four seats are played by `engine`, one game per seed. Returns the same
    /// as `py_vs_py_result`.
    pub fn self_play(
        &self,
        engine: PyObject,
        seed_start: (u64, u64),
        seed_count: u64,
        py: Python<'_>,
    ) -> Result<Vec<(Option<u8>, [i32; 4])>> {
        let engine_ref = engine.clone_ref(py);
        py.allow_threads(move || {
            let results = self.run_batch_with_layout(
                |player_ids| new_py_agent(engine, player_ids),
                |player_ids| new_py_agent(engine_ref, player_ids),
                seed_start,
                seed_count,
                1,
                &[[0, 0, 0, 0]],
            )?;
            Ok(results
                .iter()
                .map(|r| (r.winner, r.scores.map(|s| s - 25000)))
                .collect())
        })
    }

    /// Runs a single game with the challenger at seat 0 and returns
    /// `(net deltas, winner)`. Intended for counterfactual / search experiments.
    pub fn py_vs_py_single(
        &self,
        challenger: PyObject,
        champion: PyObject,
        seed_start: (u64, u64),
        py: Python<'_>,
    ) -> Result<([i32; 4], Option<u8>)> {
        py.allow_threads(move || {
            let results = self.run_batch_with_layout(
                |player_ids| new_py_agent(challenger, player_ids),
                |player_ids| new_py_agent(champion, player_ids),
                seed_start,
                1,
                1,
                &[[0, 1, 1, 1]],
            )?;
            let r = &results[0];
            Ok((r.scores.map(|s| s - 25000), r.winner))
        })
    }

    /// Forces each of `actions` at the end of `log` and plays the hand out for the samples `offset..offset + n` of
    /// the tiles hidden from `hero`. All actions share the same samples. Returns
    /// `(hand_part, kan_part)` of `hero` in action, sample order.
    ///
    /// Actions are numbered as in the policy: a tile id discards, 41 pons the last
    /// discard and 45 passes on it.
    pub fn rollout(
        &self,
        hero_engine: PyObject,
        other_engine: PyObject,
        log: Vec<String>,
        hero: u8,
        actions: Vec<usize>,
        seed: u64,
        offset: u64,
        n: u64,
        table: Vec<f32>,
        py: Python<'_>,
    ) -> Result<Vec<(i32, i32)>> {
        let rollout_variants = {
            fn engine_variant(engine: &PyObject) -> Option<V2Variant> {
                Python::with_gil(|py| {
                    let obj = engine.bind(py);
                    let kind = obj.getattr("engine_type").ok()?.extract::<String>().ok()?;
                    if kind != "heuristic-v2-rust" {
                        return None;
                    }
                    let variant = obj
                        .getattr("variant")
                        .ok()
                        .and_then(|v| v.extract::<String>().ok())
                        .unwrap_or_default();
                    Some(V2Variant::parse(&variant))
                })
            }
            engine_variant(&hero_engine).zip(engine_variant(&other_engine))
        };
        py.allow_threads(move || {
            ensure!(hero < 4 && table.len() == 5 * 25 * 7, "bad arguments");
            let events = log
                .iter()
                .map(|s| Ok(serde_json::from_str::<EventExt>(s)?.event))
                .collect::<Result<Vec<Event>>>()?;
            let jobs: Vec<_> = actions
                .iter()
                .flat_map(|&a| (offset..offset + n).map(move |i| (a, i)))
                .collect();
            let starts = jobs
                .par_iter()
                .map(|&(a, i)| {
                    let mut bytes = [0; 32];
                    bytes[..8].copy_from_slice(&seed.to_le_bytes());
                    bytes[8..16].copy_from_slice(&i.to_le_bytes());
                    let mut rng = ChaCha12Rng::from_seed(bytes);
                    let board = determinize(&events, hero, &table, &mut rng)?;
                    let event = match (a, events.last()) {
                        (0..34, _) => {
                            let pai = must_tile!(a);
                            let tsumogiri = board.agent_context().player_states[hero as usize]
                                .last_self_tsumo()
                                .is_some_and(|t| t == pai);
                            Event::Dahai {
                                actor: hero,
                                pai,
                                tsumogiri,
                            }
                        }
                        (41, Some(&Event::Dahai { actor: target, pai, .. })) => Event::Pon {
                            actor: hero,
                            target,
                            pai,
                            consumed: [pai; 2],
                        },
                        (45, _) => Event::None,
                        _ => bail!("cannot force action {a}"),
                    };
                    let mut reactions: [EventExt; 4] = Default::default();
                    reactions[hero as usize] = EventExt::no_meta(event);
                    Ok((board, reactions))
                })
                .collect::<Result<Vec<_>>>()?;

            if let Some((hero_variant, other_variant)) = rollout_variants {
                // Both policies are stateless Rust v2: play all sampled hands
                // in parallel instead of running the arena loop serially.
                return starts
                    .into_par_iter()
                    .map(|(board, reactions)| {
                        simulate_heuristic_v2_game(
                            board,
                            reactions,
                            hero,
                            hero_variant,
                            other_variant,
                        )
                    })
                    .collect();
            }

            let hero_ids = vec![hero; jobs.len()];
            let mut other_ids = vec![];
            let mut indexes = vec![];
            for i in 0..jobs.len() {
                let mut idx = [Index::default(); 4];
                for seat in 0..4_u8 {
                    idx[seat as usize] = if seat == hero {
                        Index { agent_idx: 0, player_id_idx: i }
                    } else {
                        other_ids.push(seat);
                        Index { agent_idx: 1, player_id_idx: other_ids.len() - 1 }
                    };
                }
                indexes.push(idx);
            }
            let mut agents = [
                new_py_agent(hero_engine, &hero_ids)?,
                new_py_agent(other_engine, &other_ids)?,
            ];
            let seeds = vec![(0, 0); jobs.len()];
            let results = BatchGame::tenhou_hanchan(true).run_from_batched(
                &mut agents,
                &indexes,
                &seeds,
                starts,
            )?;
            Ok(results
                .iter()
                .map(|r| (r.hand_part[hero as usize], r.kan_part[hero as usize]))
                .collect())
        })
    }

    /// Plays `seed_count` single hanchans with the human fixed at seat 0 (East)
    /// against the given engine at seats 1/2/3. Returns the per-game net score
    /// deltas (final score - 25000) of each player.
    pub fn human_vs_py(
        &self,
        engine: PyObject,
        seed_start: (u64, u64),
        seed_count: u64,
        py: Python<'_>,
    ) -> Result<Vec<[i32; 4]>> {
        py.allow_threads(move || {
            let results = self.run_batch_with_layout(
                |player_ids| HumanAgent::new_batched(player_ids).map(|a| Box::new(a) as _),
                |player_ids| new_py_agent(engine, player_ids),
                seed_start,
                seed_count,
                1,
                &[[0, 1, 1, 1]],
            )?;

            Ok(results
                .iter()
                .map(|r| r.scores.map(|s| s - 25000))
                .collect())
        })
    }

    /// Plays `seed_count` single hanchans with a Python GUI human engine fixed
    /// at seat 0 (East) against the given engine at seats 1/2/3. Returns the
    /// per-game net score deltas (final score - 25000) of each player.
    pub fn human_gui_vs_py(
        &self,
        human: PyObject,
        engine: PyObject,
        seed_start: (u64, u64),
        seed_count: u64,
        py: Python<'_>,
    ) -> Result<Vec<[i32; 4]>> {
        py.allow_threads(move || {
            let results = self.run_batch_with_layout(
                |player_ids| new_py_agent(human, player_ids),
                |player_ids| new_py_agent(engine, player_ids),
                seed_start,
                seed_count,
                1,
                &[[0, 1, 1, 1]],
            )?;

            Ok(results
                .iter()
                .map(|r| r.scores.map(|s| s - 25000))
                .collect())
        })
    }
}

impl OneVsThree {
    pub fn run_batch<C, M>(
        &self,
        new_challenger_agent: C,
        new_champion_agent: M,
        seed_start: (u64, u64),
        seed_count: u64,
    ) -> Result<Vec<GameResult>>
    where
        C: FnOnce(&[u8]) -> Result<Box<dyn BatchAgent>>,
        M: FnOnce(&[u8]) -> Result<Box<dyn BatchAgent>>,
    {
        self.run_batch_with_layout(
            new_challenger_agent,
            new_champion_agent,
            seed_start,
            seed_count,
            4,
            &[
                [0, 1, 1, 1], // split A
                [1, 0, 1, 1], // split B
                [1, 1, 0, 1], // split C
                [1, 1, 1, 0], // split D
            ],
        )
    }

    fn run_batch_with_layout<C, M>(
        &self,
        new_challenger_agent: C,
        new_champion_agent: M,
        seed_start: (u64, u64),
        seed_count: u64,
        games_per_seed: usize,
        agent_idxs_per_seed: &[[usize; 4]],
    ) -> Result<Vec<GameResult>>
    where
        C: FnOnce(&[u8]) -> Result<Box<dyn BatchAgent>>,
        M: FnOnce(&[u8]) -> Result<Box<dyn BatchAgent>>,
    {
        if let Some(dir) = &self.log_dir {
            fs::create_dir_all(dir)?;
        }

        let total_games = seed_count as usize * games_per_seed;
        log::info!(
            "seed: [{}, {}) w/ {:#x}, start {} sets, {} hanchans",
            seed_start.0,
            seed_start.0 + seed_count,
            seed_start.1,
            seed_count,
            total_games,
        );

        let seeds: Vec<_> = (seed_start.0..seed_start.0 + seed_count)
            .flat_map(|seed| iter::repeat_n((seed, seed_start.1), games_per_seed))
            .collect();

        let mut challenger_idx = 0usize;
        let mut champion_idx = 0usize;
        let mut challenger_player_ids = Vec::with_capacity(total_games);
        let mut champion_player_ids = Vec::with_capacity(total_games * 3);
        let mut indexes: Vec<[Index; 4]> = Vec::with_capacity(total_games);

        for _ in 0..seed_count as usize {
            for layout in agent_idxs_per_seed {
                let mut game_indexes = [Index::default(); 4];
                for (seat, &agent_idx) in layout.iter().enumerate() {
                    let player_id_idx = if agent_idx == 0 {
                        challenger_player_ids.push(seat as u8);
                        let i = challenger_idx;
                        challenger_idx += 1;
                        i
                    } else {
                        champion_player_ids.push(seat as u8);
                        let i = champion_idx;
                        champion_idx += 1;
                        i
                    };
                    game_indexes[seat] = Index { agent_idx, player_id_idx };
                }
                indexes.push(game_indexes);
            }
        }

        let mut agents = [
            new_challenger_agent(&challenger_player_ids)?,
            new_champion_agent(&champion_player_ids)?,
        ];
        let batch_game = BatchGame::tenhou_hanchan(self.disable_progress_bar);

        let results = batch_game.run(&mut agents, &indexes, &seeds)?;

        if let Some(dir) = &self.log_dir {
            log::info!("dumping game logs");

            let bar = if self.disable_progress_bar {
                ProgressBar::hidden()
            } else {
                ProgressBar::new(total_games as u64)
            };
            const TEMPLATE: &str = "[{elapsed_precise}] [{wide_bar}] {pos}/{len} {percent:>3}%";
            bar.set_style(ProgressStyle::with_template(TEMPLATE)?.progress_chars("#-"));
            bar.enable_steady_tick(Duration::from_millis(150));

            results
                .par_iter()
                .progress_with(bar)
                .enumerate()
                .try_for_each(|(i, game_result)| {
                    let split_name = ["a", "b", "c", "d"][i % games_per_seed];
                    let (seed, key) = game_result.seed;
                    let filename: PathBuf = [dir, &format!("{seed}_{key}_{split_name}.json.gz")]
                        .iter()
                        .collect();

                    let log = game_result.dump_json_log()?;
                    let mut comp = GzEncoder::new(log.as_bytes(), Compression::best());
                    let mut f = File::create(filename)?;
                    io::copy(&mut comp, &mut f)?;

                    anyhow::Ok(())
                })?;
        }

        Ok(results)
    }
}
