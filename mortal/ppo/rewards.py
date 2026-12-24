"""Horse-normalized reward ingredients.

For a hand with horse multiplier m, hand base H and fixed kan payments K:
    actual delta = m * H + K
Since m is independent of actions conditional on the visible state, use
    R' = E[m | s] * H + K
as the training reward: same optimal action, much lower variance, and K keeps
its correct relative weight (unlike dividing the realized delta by m).

H is per player:
  * normal tsumo: winner +6f, everyone else -2f
  * rinshan (daiminkan replacement win): winner +6f, daiminkan discarder -6f,
    others 0
  * chankan: winner +6f, robbed player -6f, others 0
  * draw: 0
"""

import gzip
import json
import numpy as np

from libriichi.algo import fan
from obs_layout import TILES_SEEN_ROW

HORSE = (0, 4, 8, 9, 13, 17, 18, 22, 26, 27, 33)
NAMES = ([f'{i}m' for i in range(1, 10)] + [f'{i}p' for i in range(1, 10)]
         + [f'{i}s' for i in range(1, 10)] + ['E', 'S', 'W', 'N', 'P', 'F', 'C'])
ID = {n: i for i, n in enumerate(NAMES)}


def replay_meta(path):
    """Returns (winner, winner_fan, is_draw, kan_net[4], hand_net[4])."""
    evs = [json.loads(l) for l in gzip.open(path, 'rt')]
    hands = [{} for _ in range(4)]
    melds = [[] for _ in range(4)]
    ankans = [[] for _ in range(4)]
    records = []
    pending_daiminkan = None
    last_kakan = None
    last_was_tsumo = False
    winner = None
    fanv = 0
    draw = False
    hand_net = [0] * 4

    def add(s, t, k=1):
        hands[s][t] = hands[s].get(t, 0) + k

    for e in evs:
        t = e['type']
        if t == 'start_kyoku':
            hands = [{} for _ in range(4)]
            melds = [[] for _ in range(4)]
            ankans = [[] for _ in range(4)]
            records = []
            pending_daiminkan = None
            last_kakan = None
            last_was_tsumo = False
            for s, h in enumerate(e['tehais']):
                for x in h:
                    add(s, ID[x])
        elif t == 'tsumo':
            add(e['actor'], ID[e['pai']])
            last_was_tsumo = True
            continue
        elif t == 'dahai':
            add(e['actor'], ID[e['pai']], -1)
            pending_daiminkan = None
        elif t == 'pon':
            s = e['actor']
            for y in e['consumed']:
                add(s, ID[y], -1)
            melds[s].append([ID[e['pai']]] * 3)
            pending_daiminkan = None
        elif t == 'daiminkan':
            s = e['actor']
            for y in e['consumed']:
                add(s, ID[y], -1)
            melds[s].append([ID[e['pai']]] * 4)
            records.append(('daiminkan', s, e['target']))
            pending_daiminkan = (s, e['target'])
        elif t == 'kakan':
            s = e['actor']; x = ID[e['pai']]
            add(s, x, -1)
            for m in melds[s]:
                if m[0] == x and len(m) == 3:
                    m.append(x); break
            records.append(('kakan', s, None))
            last_kakan = x
            pending_daiminkan = None
        elif t == 'ankan':
            s = e['actor']; x = ID[e['consumed'][0]]
            for _ in e['consumed']:
                add(s, x, -1)
            ankans[s].append([x])
            records.append(('ankan', s, None))
            pending_daiminkan = None
        elif t == 'hora':
            actor, target = e['actor'], e['target']
            is_ron = actor != target
            winner = actor
            if is_ron and records and records[-1][0] == 'kakan' \
                    and records[-1][1] == target:
                records.pop()  # robbed kakan does not hold
            counts = [max(0, hands[actor].get(i, 0)) for i in range(34)]
            if is_ron and last_kakan is not None:
                counts[last_kakan] += 1
            fanv = fan(counts, melds[actor], [m[0] for m in ankans[actor]])
            if is_ron:
                hand_net = [0] * 4
                hand_net[actor] = 6 * fanv
                hand_net[target] = -6 * fanv
            else:
                rinshan = (pending_daiminkan is not None
                           and pending_daiminkan[0] == actor
                           and last_was_tsumo)
                if rinshan:
                    hand_net = [0] * 4
                    hand_net[actor] = 6 * fanv
                    hand_net[pending_daiminkan[1]] = -6 * fanv
                else:
                    hand_net = [-2 * fanv] * 4
                    hand_net[actor] = 6 * fanv
            pending_daiminkan = None
        elif t == 'ryukyoku':
            draw = True
        if t != 'tsumo':
            last_was_tsumo = False

    kan_net = [0] * 4
    if winner is not None and not draw:
        for kind, a, tg in records:
            if kind == 'daiminkan':
                kan_net[tg] -= 3
                kan_net[a] += 3
            elif kind == 'kakan':
                for p in range(4):
                    if p != a:
                        kan_net[p] -= 1
                kan_net[a] += 3
            else:
                for p in range(4):
                    if p != a:
                        kan_net[p] -= 2
                kan_net[a] += 6
    return winner, fanv, draw, kan_net, hand_net


def expected_m(obs):
    """obs: (N, C, 34) or (C, 34). Returns E[horse multiplier] per sample."""
    a = np.asarray(obs)
    single = a.ndim == 2
    if single:
        a = a[None]
    seen = np.rint(a[:, TILES_SEEN_ROW, :] * 4).astype(np.int32)
    n = 136 - seen.sum(axis=1)
    horse = 44 - seen[:, list(HORSE)].sum(axis=1)
    n = np.maximum(n, 1)
    em = 1.0 + 2.0 * horse / n
    return float(em[0]) if single else em


def normalized_rewards(obs, meta, pid):
    """R' = E[m|s] * H + K for every decision in a hand."""
    H = float(meta[4][pid])
    K = float(meta[3][pid])
    return expected_m(obs) * H + K
