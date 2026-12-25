# AGENTS.md

This file gives every new opencode session the baseline context about the
Mortal project. Read it first, then follow up with targeted exploration (`ls`,
`grep`, reading key files) instead of a blind full-project read.

## What this project is

Mortal (凡夫) is a free, open-source AI for Japanese riichi mahjong, powered by
deep reinforcement learning. Code is licensed AGPL-3.0-or-later.

## Repository layout (Rust workspace + Python engine)

- `Cargo.toml` — root Cargo workspace, resolver "3". Members: `libriichi`,
  `exe-wrapper`, `play`.
- `libriichi/` — the core. A Rust crate (`[lib] name = "riichi"`) exposing a
  Python module via **PyO3 0.25** (crate-type `cdylib` + `rlib`). Builds the
  compiled game/dataset backend. Deps: `boomphf`, `ndarray`, `numpy`, `rayon`.
  Edition 2024. Build script uses `pyo3-build-config`.
  Features: `default = ["pymod", "mimalloc"]`, plus `abi3`.
- `exe-wrapper/` — small wrapper crate (likely the distributed engine binary).
- `play/` — an interactive/serving crate for playing against the AI.
- `mortal/` — **Python training/self-play engine**:
  - `engine.py`, `model.py`, `heuristic_v2.py`, `common.py`, `prelude.py`,
    `lr_scheduler.py`.
  - `search.py` — optional simulation of close discards and pons, off by default; enabled
    by `play_human.py --search` (needs `shanten_table.npy`).
  - `ppo/` — self-play PPO training (`python -m ppo.train` from `mortal/`;
    `ppo/iter13.sh` has the released settings). Configured by `SP_*` environment
    variables, not by `config.toml`; outputs go to `runs/ppo` (git-ignored).
  - `config.py` / `config.example.toml` — config is TOML; path from env
    `MORTAL_CFG` (default `config.toml`); `device` value `auto` is resolved by
    `MORTAL_DEVICE` env or torch availability.
  - `mortal/libriichi.so` is the built pyo3 module (generated, not committed).
- `log-viewer/` — browser tool for viewing game logs (`index.example.html`,
  `render_log.py`, `files/`). Note: `files/` is excluded from typos checks.
- `docs/` — mdbook (`book.toml`) documentation; user + online + perf + ref.

## Conventions

- Rust: stable-ish 2024 edition; format with `cargo fmt`, lint `cargo clippy`.
- Python engine is driven by `config.toml`; add new knobs there and in
  `config.example.toml`.
- Typos: config in `typos.toml`; avoid introducing misspelled identifiers.
- Any code/docs here are AGPL-3.0-or-later — preserve license headers/attributions.

## Useful commands (run from repo root)

- `cargo build --release` — build; the game logic (libriichi) needs pyo3 env.
- `cargo test`.
- `cargo build -p libriichi --lib` — build/check the core crate (Python
  extension module `libriichi.so`; needs pyo3 env).
- `cargo build -p libriichi --bins --no-default-features` — build the
  standalone binary (`stat`). Do NOT enable the default
  `pymod` feature here, or they fail to link against libpython.
- Python engine: invoked via the `mortal/` scripts (e.g. `mortal/play_human.py`),
  picking config through `MORTAL_CFG`.
- `mdbook serve` inside `docs/` — local docs preview.

## Current state / handoff

- The shipped model, evaluation protocol, and a map of what has already been
  tried (including negative results) are in `HANDOFF.md` at the repo root.
  Read it before starting new training or evaluation work.
- Shipped model: `mortal/mortal.pth` = 96×24 **v5 feature PPO iter13**
  (built from big-batch iter6 with 4 extra per-tile input rows: v2 live
  ukeire/waits, post-discard shanten, fan-weighted waits, v2 best-discard
  one-hot; trained on a 512×34 obs and since converted
  losslessly to the v6 layout, 427×34; Python-side row indices live in
  `mortal/obs_layout.py`). Greedy inference in `MortalEngine` applies
  rank-reflection symmetry TTA, then wait guard, pon guard, fan guard and the
  Rust backward-induction hand DP guard (`enable_hand_dp`, default on). Since the
  2026-12-24 rule fix (luxury seven pairs win, no kokushi) the released policy
  scored net +0.378 vs v2 on 40k seeds; the hand DP guard adds +0.028±0.015 over
  100k fresh seeds (three batteries, all positive; see `HANDOFF.md`). On
  40k old-rule seeds iter13 reaches self-draw 25.11% and net +0.4169 vs v2; iter13 adds net
  +0.0269 and self-draw +0.17pp over v5 iter8. It significantly beats
  `mortal/heuristic_v2.py` (see `HANDOFF.md`).
- Evaluation must use a fixed seed battery and cluster the bootstrap by seed;
  a single seed batch of a few thousand games is not enough to claim a gain.

## Working rules for the assistant

- Confirm the concrete task before diverging; if a long session drifts from the
  user's goal, surface that and re-align rather than continuing silently.
- When asked to "read the project", reuse this file and explore only what the
  current task actually needs.
