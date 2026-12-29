"""Decides close discards and all pons by simulation instead of by the policy alone.

Discards are searched when the policy gives another one at least `MIN_PROB`; pon
versus pass is always searched because the policy is often sure and wrong there.
Every candidate is played to the end of the hand many times. The tiles the player
cannot see are resampled each time, so nothing hidden leaks in.
"""
import json
import os
import zlib

import numpy as np

from engine import MortalEngine
from heuristic_v2 import RustHeuristicV2Engine
from libriichi.arena import OneVsThree
from libriichi.state import PlayerState
from obs_layout import TILES_SEEN_ROW

MIN_PROB = 0.05
MAX_ALTERNATIVES = 3
# (samples so far, z-score an alternative needs to stay in the race)
DISCARD_SCHEDULE = ((128, 0.), (256, 0.5), (512, 1.), (1024, 1.))
PON_SCHEDULE = ((64, 0.), *DISCARD_SCHEDULE)
PON, PASS = 41, 45
# 1/5/9 of each suit, east and red dragon.
HORSE_TILES = [0, 4, 8, 9, 13, 17, 18, 22, 26, 27, 33]
# Shanten counts of players by [melds][discards][shanten], shape (5, 25, 7).
SHANTEN_TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shanten_table.npy')


class SearchEngine(MortalEngine):
    enable_search = True

    def __init__(self, brain, dqn, is_oracle, version, **kwargs):
        super().__init__(brain, dqn, is_oracle, version, **kwargs)
        # Plays the simulated hands; skips the slower TTA and guards.
        self._fast = MortalEngine(
            brain, dqn, is_oracle, version, device=self.device, enable_amp=self.enable_amp,
            enable_rule_based_agari_guard=True, name='search', enable_wait_guard=False,
            enable_reflection_tta=False, enable_pon_guard=False, enable_fan_guard=False,
            enable_hand_dp=False,
        )
        self._opponent = RustHeuristicV2Engine('v2')
        self._env = OneVsThree(disable_progress_bar=True)
        self._table = np.load(SHANTEN_TABLE).ravel().tolist()

    def search_action(self, log, actor, action, q_values):
        if action in (PON, PASS):
            cands = [PON + PASS - action]
            schedule = PON_SCHEDULE
        else:
            probs = np.asarray(q_values[:34])
            cands = [int(t) for t in np.argsort(-probs) if t != action and probs[t] >= MIN_PROB]
            cands = cands[:MAX_ALTERNATIVES]
            schedule = DISCARD_SCHEDULE
        if not cands:
            return action

        multiplier = self._expected_horse_multiplier(log, actor)
        seed = zlib.crc32('\n'.join(log).encode())
        gains = {t: [] for t in cands}
        done = 0
        for total, min_z in schedule:
            n = total - done
            res = self._env.rollout(self._fast, self._opponent, log, actor, [action, *cands],
                                    seed, done, n, self._table)
            hand, kan = np.asarray(res, dtype=np.float64).reshape(-1, n, 2).transpose(2, 0, 1)
            value = hand * multiplier + kan
            for t, v in zip(cands, value[1:]):
                gains[t].append(v - value[0])
            done = total
            mean = {t: np.concatenate(gains[t]).mean() for t in cands}
            std = {t: np.concatenate(gains[t]).std() for t in cands}
            cands = [t for t in cands if mean[t] > min_z * std[t] / total ** 0.5]
            if not cands:
                return action
        return max(cands, key=mean.get)

    def _expected_horse_multiplier(self, log, actor):
        state = PlayerState(actor)
        for line in log:
            state.update(line)
        obs, _ = state.encode_obs(self.version, False)
        seen = np.rint(obs[TILES_SEEN_ROW] * 4)
        return 1 + 2 * (len(HORSE_TILES) * 4 - seen[HORSE_TILES].sum()) / (136 - seen.sum())
