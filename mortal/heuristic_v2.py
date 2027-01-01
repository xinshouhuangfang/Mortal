"""ukeire v2: live-tile-weighted ukeire + evaluated pon decisions.

Differences from heuristic.HeuristicEngine (v1):
  * ukeire weights use `tiles_seen` decoded from the observation (live tiles),
    instead of assuming all 4 copies minus own hand are available;
  * pon is taken only when the simulated post-pon hand is strictly closer to
    tenpai than the current hand, instead of unconditionally.

Still assumes: daiminkan is always good, ankan/kakan are skipped, no riichi/chi
(the local rules disable them anyway).
"""

import numpy as np

from libriichi.algo import best_discard, shanten
from libriichi.consts import ACTION_SPACE
from obs_layout import KAN_SELECT_ROW, OBS_VERSION, PASS_TILE_ROW, TILES_SEEN_ROW


ND_MAX = 4


def _keep_score(counts, t):
    c = int(counts[t])
    if t >= 27:
        return c * 4
    suit = t // 9
    nb = 0
    for d in (-2, -1, 1, 2):
        u = t + d
        if 0 <= u < 27 and u // 9 == suit:
            nb += int(counts[u])
    return c * 4 + nb


def _hand_counts(obs):
    return np.rint(np.asarray(obs)[:4].sum(axis=0)).astype(int)


def _seen_counts(obs):
    return np.rint(np.asarray(obs)[TILES_SEEN_ROW] * 4).astype(int)


def best_discard_v2(counts, len_div3, legal, seen):
    best = None
    for t in range(34):
        if not legal[t] or counts[t] == 0:
            continue
        c2 = counts.copy()
        c2[t] -= 1
        s = shanten(c2.tolist(), len_div3)
        ukeire = 0
        for u in range(34):
            rem = 4 - int(seen[u])
            if rem <= 0:
                continue
            c3 = c2.copy()
            c3[u] += 1
            if shanten(c3.tolist(), len_div3) < s:
                ukeire += rem
        key = (s, -ukeire, _keep_score(counts, t), t)
        if best is None or key < best[0]:
            best = (key, t)
    return -1 if best is None else best[1]


def _should_pon(counts, len_div3, obs, seen, legal):
    p = int(np.argmax(np.asarray(obs)[PASS_TILE_ROW]))
    if counts[p] < 2:
        return False
    s_now = shanten(counts.tolist(), len_div3)
    h = counts.copy()
    h[p] -= 2
    legal2 = [1 if h[t] > 0 else 0 for t in range(34)]
    t = best_discard_v2(h, len_div3 - 1, legal2, seen)
    if t < 0:
        return False
    c = h.copy()
    c[t] -= 1
    s_pon = shanten(c.tolist(), len_div3 - 1)
    return s_pon < s_now


class RustHeuristicV2Engine:
    """Native Rust port of :class:`HeuristicV2Engine`.

    The actual decisions are computed in libriichi without Python callbacks.
    """
    engine_type = 'heuristic-v2-rust'
    is_oracle = False
    version = OBS_VERSION
    enable_quick_eval = False
    enable_rule_based_agari_guard = False

    def __init__(self, name='heuristic_v2', variant=''):
        self.name = name
        self.variant = variant


class HeuristicV2Engine:
    engine_type = 'mortal'
    is_oracle = False
    version = OBS_VERSION
    enable_quick_eval = False
    enable_rule_based_agari_guard = False

    def __init__(self, name='heuristic_v2', use_calls=True, use_kan=True):
        self.name = name
        self.use_calls = use_calls
        self.use_kan = use_kan
        self.kan_calls = {'daiminkan': 0, 'ankan': 0, 'kakan': 0}

    def _choose(self, obs, mask):
        obs = np.asarray(obs)
        mask = np.asarray(mask).astype(bool)
        if mask[43]:
            return 43

        # Extra row asked by the engine when a kan choice is needed.
        if obs[KAN_SELECT_ROW, 0] > 0.5:
            for i in range(34):
                if mask[i]:
                    return i
            return 45

        counts = _hand_counts(obs)
        seen = _seen_counts(obs)
        len_div3 = ND_MAX - max(0, 14 - int(counts.sum())) // 3
        legal = mask[:34].tolist()

        if self.use_calls and self.use_kan and mask[42]:
            if not any(legal):
                self.kan_calls['daiminkan'] += 1
            elif any(int(c) == 4 for c in counts):
                self.kan_calls['ankan'] += 1
            else:
                self.kan_calls['kakan'] += 1
            return 42  # daiminkan / ankan / kakan
        if any(legal):
            tile = best_discard_v2(counts, len_div3, legal, seen)
            if tile >= 0:
                return tile

        if self.use_calls:
            if mask[41] and _should_pon(counts, len_div3, obs, seen, legal):
                return 41

        if mask[45]:
            return 45

        for i in range(ACTION_SPACE):
            if mask[i]:
                return i
        return ACTION_SPACE - 1

    def react_batch(self, obs, masks, invisible_obs=None):
        actions, q_values, is_greedy = [], [], []
        for o, m in zip(obs, masks):
            a = self._choose(o, m)
            q = [0.0] * len(m)
            q[a] = 1.0
            actions.append(a)
            q_values.append(q)
            is_greedy.append(False)
        return actions, q_values, [list(m) for m in masks], is_greedy
