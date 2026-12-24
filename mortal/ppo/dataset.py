"""Turns generated game logs into in-memory PPO training arrays."""
import glob
import mmap
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from libriichi.consts import ACTION_SPACE, obs_shape
from libriichi.dataset import GameplayLoader
from ppo.rewards import expected_m, replay_meta

CHUNK_FILES = 400
# Linux value; missing from the mmap module of older Pythons.
MAP_NORESERVE = getattr(mmap, 'MAP_NORESERVE', 0x4000)
# Upper bound of decisions in one game (all four seats, 84 live tiles).
MAX_STATES_PER_FILE = 400


def _reserve(shape, dtype):
    """Uninitialised array whose pages are only committed once written, so it can
    be sized by an upper bound instead of parsing every log twice."""
    size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_NORESERVE
    return np.frombuffer(mmap.mmap(-1, size, flags=flags), dtype=dtype).reshape(shape)


def load_dataset(log_dirs, version, workers=12):
    """Returns (obs float16, actions, masks, returns, trajectory lengths, stats)."""
    files = [f for d in log_dirs for f in sorted(glob.glob(os.path.join(d, '*.json.gz')))]
    if not files:
        raise RuntimeError(f'no log files in {log_dirs}')
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        metas = list(ex.map(replay_meta, files, chunksize=32))
    t_meta = time.time() - t0

    loader = GameplayLoader(version, oracle=False, player_names=['trainee'],
                            always_include_kan_select=True)
    cap = len(files) * MAX_STATES_PER_FILE
    obs = _reserve((cap, *obs_shape(version)), np.float16)
    act = _reserve((cap,), np.int64)
    mask = _reserve((cap, ACTION_SPACE), np.bool_)
    ret = _reserve((cap,), np.float32)

    def fill(job):
        game, actions, meta, a = job
        b = a + len(actions)
        # float32 -> float16 dominates the loading time; numpy releases the GIL.
        for i, o in enumerate(game.take_obs(), a):
            obs[i] = o
        for i, m in enumerate(game.take_masks(), a):
            mask[i] = m
        act[a:b] = actions
        _, _, _, kan_net, hand_net = meta
        pid = game.take_player_id()
        ret[a:b] = np.float32(float(expected_m(obs[a])) * hand_net[pid] + kan_net[pid])

    lengths = []
    pos = n_win = n_draw = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for c in range(0, len(files), CHUNK_FILES):
            jobs = []
            loaded = loader.load_gz_log_files(files[c:c + CHUNK_FILES])
            for meta, games in zip(metas[c:c + CHUNK_FILES], loaded):
                for game in games:
                    actions = game.take_actions()
                    if not actions:
                        continue
                    jobs.append((game, actions, meta, pos))
                    lengths.append(len(actions))
                    pos += len(actions)
                    n_draw += meta[2]
                    n_win += not meta[2] and meta[0] == game.take_player_id()
            if pos > cap:
                raise RuntimeError('MAX_STATES_PER_FILE is too small')
            for _ in ex.map(fill, jobs, chunksize=16):
                pass
    n = len(lengths)
    stats = (f'files={len(files)} traj={n:,} states={pos:,} meta={t_meta:.1f}s '
             f'load={time.time() - t0 - t_meta:.1f}s win={n_win / n:.3f} draw={n_draw / n:.3f} '
             f'R mean={ret[:pos].mean():+.3f} std={ret[:pos].std():.3f}')
    return obs[:pos], act[:pos], mask[:pos], ret[:pos], lengths, stats
