use super::board::{Board, BoardState, Poll};
use super::result::GameResult;
use crate::agent::BatchAgent;
use crate::mjai::{Event, EventExt};
use std::time::Duration;
use std::{array, mem};

use anyhow::{Result, ensure};
use indicatif::{ProgressBar, ProgressStyle};
use ndarray::prelude::*;

pub struct BatchGame {
    pub init_scores: [i32; 4],
    pub disable_progress_bar: bool,
}

#[derive(Clone, Copy, Default)]
pub struct Index {
    /// For `Game` to find a specific `Agent` (game -> agent).
    pub agent_idx: usize,
    /// For `Agent` to find a specific player ID (agent -> game).
    pub player_id_idx: usize,
}

#[derive(Default)]
struct Game {
    seed: (u64, u64),
    indexes: [Index; 4],

    oracle_obs_versions: [Option<u32>; 4],
    invisible_state_cache: [Option<Array2<f32>>; 4],

    last_reactions: [EventExt; 4], // cached for poll phase

    board: BoardState,
    kyoku: u8,
    honba: u8,
    kyotaku: u8,
    scores: [i32; 4],
    game_log: Vec<Vec<EventExt>>,

    kyoku_started: bool,
    ended: bool,
}

impl Game {
    /// Returns iff any player in the game can act or the game has ended.
    fn poll(&mut self, agents: &mut [Box<dyn BatchAgent>]) -> Result<()> {
        if self.ended {
            return Ok(());
        }

        if !self.kyoku_started {
            let mut next_board = Board {
                kyoku: self.kyoku,
                honba: self.honba,
                kyotaku: self.kyotaku,
                scores: self.scores,
                ..Default::default()
            };
            next_board.init_from_seed(self.seed);
            self.board = next_board.into_state();
            self.kyoku_started = true;
        }

        let reactions = mem::take(&mut self.last_reactions);
        let poll = self.board.poll(reactions)?;
        match poll {
            Poll::InGame => {
                let ctx = self.board.agent_context();
                for (player_id, state) in ctx.player_states.iter().enumerate() {
                    if !state.last_cans().can_act() {
                        continue;
                    }

                    let invisible_state = self.oracle_obs_versions[player_id]
                        .map(|ver| self.board.encode_oracle_obs(player_id as u8, ver));
                    self.invisible_state_cache[player_id].clone_from(&invisible_state);

                    let idx = self.indexes[player_id];
                    agents[idx.agent_idx].set_scene(
                        idx.player_id_idx,
                        ctx.log,
                        state,
                        invisible_state,
                    )?;
                }
            }

            Poll::End => {
                self.kyoku_started = false;

                for idx in &self.indexes {
                    agents[idx.agent_idx].end_kyoku(idx.player_id_idx)?;
                }

                let kyoku_result = self.board.end();
                self.scores = kyoku_result.scores;

                let logs = self.board.take_log();
                self.game_log.push(logs);

                self.ended = true;
                return Ok(());
            }
        };

        Ok(())
    }

    fn commit(&mut self, agents: &mut [Box<dyn BatchAgent>]) -> Result<Option<GameResult>> {
        if self.ended {
            let names = array::from_fn(|i| agents[self.indexes[i].agent_idx].name());
            let game_log = mem::take(&mut self.game_log);
            let winner = game_log
                .iter()
                .flatten()
                .rev()
                .find_map(|ev| match ev.event {
                    Event::Hora { actor, .. } => Some(actor),
                    _ => None,
                });
            let game_result = GameResult {
                names,
                scores: self.scores,
                seed: self.seed,
                game_log,
                winner,
                hand_part: self.board.hand_part,
                kan_part: self.board.kan_part,
            };

            for idx in &self.indexes {
                agents[idx.agent_idx].end_game(idx.player_id_idx, &game_result)?;
            }
            return Ok(Some(game_result));
        }

        let ctx = self.board.agent_context();
        for (player_id, state) in ctx.player_states.iter().enumerate() {
            if !state.last_cans().can_act() {
                continue;
            }

            let invisible_state = self.invisible_state_cache[player_id].take();

            let idx = self.indexes[player_id];
            self.last_reactions[player_id] = agents[idx.agent_idx].get_reaction(
                idx.player_id_idx,
                ctx.log,
                state,
                invisible_state,
            )?;
        }

        Ok(None)
    }

    /// Advances the game through non-deferred decisions until a deferred
    /// agent needs to react (returns the waiting player ids), or until the
    /// game ends (returns `None` and sets `self.ended`).
    fn advance_until_deferred(
        &mut self,
        agents: &mut [Box<dyn BatchAgent>],
        deferred: &[bool],
    ) -> Result<Option<Vec<u8>>> {
        loop {
            if self.ended {
                return Ok(None);
            }

            if !self.kyoku_started {
                let mut next_board = Board {
                    kyoku: self.kyoku,
                    honba: self.honba,
                    kyotaku: self.kyotaku,
                    scores: self.scores,
                    ..Default::default()
                };
                next_board.init_from_seed(self.seed);
                self.board = next_board.into_state();
                self.kyoku_started = true;
            }

            let reactions = mem::take(&mut self.last_reactions);
            let poll = self.board.poll(reactions)?;
            match poll {
                Poll::InGame => {
                    let mut waiting = Vec::new();
                    {
                        let ctx = self.board.agent_context();
                        for (player_id, state) in ctx.player_states.iter().enumerate() {
                            if !state.last_cans().can_act() {
                                continue;
                            }

                            let invisible_state = self.oracle_obs_versions[player_id]
                                .map(|ver| self.board.encode_oracle_obs(player_id as u8, ver));
                            self.invisible_state_cache[player_id].clone_from(&invisible_state);

                            let idx = self.indexes[player_id];
                            agents[idx.agent_idx].set_scene(
                                idx.player_id_idx,
                                ctx.log,
                                state,
                                invisible_state,
                            )?;
                            if deferred[idx.agent_idx] {
                                waiting.push(player_id as u8);
                            }
                        }
                    }

                    // Resolve non-deferred players in this cycle now; deferred ones
                    // wait for the outer batch flush.
                    let ctx = self.board.agent_context();
                    for (player_id, state) in ctx.player_states.iter().enumerate() {
                        if !state.last_cans().can_act() {
                            continue;
                        }
                        let idx = self.indexes[player_id];
                        if deferred[idx.agent_idx] {
                            continue;
                        }

                        let invisible_state = self.invisible_state_cache[player_id].take();
                        self.last_reactions[player_id] = agents[idx.agent_idx].get_reaction(
                            idx.player_id_idx,
                            ctx.log,
                            state,
                            invisible_state,
                        )?;
                    }

                    if !waiting.is_empty() {
                        return Ok(Some(waiting));
                    }
                }

                Poll::End => {
                    self.kyoku_started = false;

                    for idx in &self.indexes {
                        agents[idx.agent_idx].end_kyoku(idx.player_id_idx)?;
                    }

                    let kyoku_result = self.board.end();
                    self.scores = kyoku_result.scores;

                    let logs = self.board.take_log();
                    self.game_log.push(logs);

                    self.ended = true;
                    return Ok(None);
                }
            }
        }
    }

    /// Resolves the reactions of players that blocked `advance_until_deferred`
    /// after their deferred agents have been flushed.
    fn resolve_deferred(
        &mut self,
        players: &[u8],
        agents: &mut [Box<dyn BatchAgent>],
    ) -> Result<()> {
        let ctx = self.board.agent_context();
        for &player_id in players {
            let player_id = player_id as usize;
            let invisible_state = self.invisible_state_cache[player_id].take();
            let idx = self.indexes[player_id];
            self.last_reactions[player_id] = agents[idx.agent_idx].get_reaction(
                idx.player_id_idx,
                ctx.log,
                &ctx.player_states[player_id],
                invisible_state,
            )?;
        }
        Ok(())
    }
}

impl BatchGame {
    pub const fn tenhou_hanchan(disable_progress_bar: bool) -> Self {
        Self {
            init_scores: [25000; 4],
            disable_progress_bar,
        }
    }

    pub fn run(
        &self,
        agents: &mut [Box<dyn BatchAgent>],
        indexes: &[[Index; 4]],
        seeds: &[(u64, u64)],
    ) -> Result<Vec<GameResult>> {
        self.run_from(agents, indexes, seeds, vec![])
    }

    /// Like `run`, but starts from prepared boards with the given first
    /// reactions when `starts` is not empty.
    pub fn run_from(
        &self,
        agents: &mut [Box<dyn BatchAgent>],
        indexes: &[[Index; 4]],
        seeds: &[(u64, u64)],
        starts: Vec<(BoardState, [EventExt; 4])>,
    ) -> Result<Vec<GameResult>> {
        let mut games = self.prepare_games(agents, indexes, seeds, starts)?;

        let mut game_results = vec![GameResult::default(); games.len()];
        let mut to_remove = vec![];
        let mut cycles = 0;
        let mut actions = 0;

        let bar = self.progress_bar(games.len())?;

        while !games.is_empty() {
            for (_, game) in &mut games {
                game.poll(agents)?;
            }

            for (idx_for_rm, (game_idx, game)) in games.iter_mut().enumerate() {
                if let Some(game_result) = game.commit(agents)? {
                    game_results[*game_idx] = game_result;
                    to_remove.push(idx_for_rm);
                }
            }

            for idx_for_rm in to_remove.drain(..).rev() {
                games.swap_remove(idx_for_rm);
                bar.inc(1);
            }

            cycles += 1;
            actions += games.len();

            let secs = bar.elapsed().as_secs_f64();
            bar.set_message(format!(
                "cycles: {cycles} ({:.3} cycle/s), actions: {actions} ({:.3} action/s)",
                cycles as f64 / secs,
                actions as f64 / secs,
            ));
        }
        bar.abandon();

        Ok(game_results)
    }

    fn prepare_games(
        &self,
        agents: &mut [Box<dyn BatchAgent>],
        indexes: &[[Index; 4]],
        seeds: &[(u64, u64)],
        starts: Vec<(BoardState, [EventExt; 4])>,
    ) -> Result<Vec<(usize, Box<Game>)>> {
        ensure!(!agents.is_empty());
        ensure!(!indexes.is_empty());
        ensure!(
            indexes.len() == seeds.len(),
            "expected `indexes.len() == seeds.len()`, got {} and {}",
            indexes.len(),
            seeds.len(),
        );

        let mut games = indexes
            .iter()
            .zip(seeds)
            .enumerate()
            .map(|(game_idx, (idxs, &seed))| {
                let mut oracle_obs_versions = [None; 4];
                for (i, idx) in idxs.iter().enumerate() {
                    agents[idx.agent_idx].start_game(idx.player_id_idx)?;
                    oracle_obs_versions[i] = agents[idx.agent_idx].oracle_obs_version();
                }

                let game = Box::new(Game {
                    seed,
                    indexes: *idxs,
                    scores: self.init_scores,
                    oracle_obs_versions,
                    ..Default::default()
                });
                Ok((game_idx, game))
            })
            .collect::<Result<Vec<_>>>()?;

        for ((_, game), (board, reactions)) in games.iter_mut().zip(starts) {
            game.board = board;
            game.last_reactions = reactions;
            game.kyoku_started = true;
        }
        Ok(games)
    }

    fn progress_bar(&self, len: usize) -> Result<ProgressBar> {
        let bar = if self.disable_progress_bar {
            ProgressBar::hidden()
        } else {
            ProgressBar::new(len as u64)
        };
        const TEMPLATE: &str =
            "{spinner:.cyan} {msg}\n[{elapsed_precise}] [{wide_bar}] {pos}/{len} {percent:>3}%";
        let style = ProgressStyle::with_template(TEMPLATE)?
            .tick_chars(".oO°Oo*")
            .progress_chars("#-");
        bar.set_style(style);
        bar.enable_steady_tick(Duration::from_millis(150));
        Ok(bar)
    }

    /// Like `run_from`, but advances each game through fast decisions until a
    /// deferred agent (`BatchAgent::is_deferred`) must react, then flushes all
    /// deferred agents once for the whole batch. This keeps the Python model's
    /// inference batches large even when games drift apart in turn order.
    pub fn run_from_batched(
        &self,
        agents: &mut [Box<dyn BatchAgent>],
        indexes: &[[Index; 4]],
        seeds: &[(u64, u64)],
        starts: Vec<(BoardState, [EventExt; 4])>,
    ) -> Result<Vec<GameResult>> {
        let mut games = self.prepare_games(agents, indexes, seeds, starts)?;
        let deferred: Vec<bool> = agents.iter().map(|a| a.is_deferred()).collect();

        let mut game_results = vec![GameResult::default(); games.len()];
        let mut to_remove = vec![];
        let mut blocked: Vec<(usize, Vec<u8>)> = vec![];
        let mut cycles = 0;
        let mut actions = 0;

        let bar = self.progress_bar(games.len())?;

        while !games.is_empty() {
            blocked.clear();
            to_remove.clear();
            for (gi, (game_idx, game)) in games.iter_mut().enumerate() {
                match game.advance_until_deferred(agents, &deferred)? {
                    Some(players) => blocked.push((gi, players)),
                    None => {
                        if let Some(game_result) = game.commit(agents)? {
                            game_results[*game_idx] = game_result;
                            to_remove.push(gi);
                        }
                    }
                }
            }

            for (agent, &is_deferred) in agents.iter_mut().zip(&deferred) {
                if is_deferred {
                    agent.flush_batch()?;
                }
            }

            for (gi, players) in &blocked {
                games[*gi].1.resolve_deferred(players, agents)?;
            }

            for idx_for_rm in to_remove.drain(..).rev() {
                games.swap_remove(idx_for_rm);
                bar.inc(1);
            }

            cycles += 1;
            actions += games.len();

            let secs = bar.elapsed().as_secs_f64();
            bar.set_message(format!(
                "cycles: {cycles} ({:.3} cycle/s), actions: {actions} ({:.3} action/s)",
                cycles as f64 / secs,
                actions as f64 / secs,
            ));
        }
        bar.abandon();

        Ok(game_results)
    }
}
