#!/usr/bin/env python3
"""Analyze human-vs-AI game logs.

Reports per-game results and compares the human's decisions with the
heuristic_v2 reference (agreement, ukeire loss, worst decisions).

Usage:
  python analyze_play.py                    # last 5 games in play_human_logs
  python analyze_play.py --last 20
  python analyze_play.py --log_dir some_dir --last 10

If libpython is not found:
  LD_LIBRARY_PATH=/root/miniconda3/lib python analyze_play.py ...
"""

import argparse
import glob
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from libriichi.dataset import GameplayLoader
from libriichi.algo import shanten
from heuristic_v2 import HeuristicV2Engine, _hand_counts, _seen_counts
from obs_layout import OBS_VERSION

TILE_NAMES = (
    [f'{i}m' for i in range(1, 10)]
    + [f'{i}p' for i in range(1, 10)]
    + [f'{i}s' for i in range(1, 10)]
    + ['E', 'S', 'W', 'N', 'P', 'F', 'C']
)


def ukeire(counts, len_div3, seen):
    s = shanten(counts.tolist(), len_div3)
    total = 0
    for u in range(34):
        left = 4 - int(seen[u])
        if left <= 0:
            continue
        c = counts.copy()
        c[u] += 1
        if shanten(c.tolist(), len_div3) < s:
            total += left
    return s, total


def hand_str(counts):
    return ' '.join(f'{TILE_NAMES[t]}x{counts[t]}' for t in range(34) if counts[t] > 0)


def load_events(path):
    with gzip.open(path, 'rt') as f:
        return [json.loads(line) for line in f]


def main():
    parser = argparse.ArgumentParser(description='分析人机对战牌谱')
    parser.add_argument('--log_dir', default='play_human_logs')
    parser.add_argument('--last', type=int, default=5, help='只分析最近 N 局')
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.log_dir, '*.json.gz')),
                   key=os.path.getmtime)[-args.last:]
    if not files:
        raise SystemExit(f'no logs in {args.log_dir}')

    teacher = HeuristicV2Engine('heuristic_v2')
    stats = {'games': 0, 'win': 0, 'lose': 0, 'draw': 0, 'net': 0}
    decisions = {'n': 0, 'agree': 0, 'discards': 0, 'worse': [], 'better': 0,
                 'calls': 0, 'call_diff': 0}
    rows = []

    for path in files:
        evs = load_events(path)
        names = evs[0]['names']
        human = names.index('human') if 'human' in names else 0
        draws = [0] * 4
        hora = None
        for ev in evs:
            if ev['type'] == 'tsumo' and hora is None:
                draws[ev['actor']] += 1
            elif ev['type'] == 'hora':
                hora = ev
        if hora is not None:
            winner = hora['actor']
            net = hora['deltas'][human]
            if winner == human:
                stats['win'] += 1
            else:
                stats['lose'] += 1
            wdraws = draws[winner]
            wname = names[winner]
        else:
            net = 0
            stats['draw'] += 1
            wdraws = None
            wname = 'draw'
        stats['games'] += 1
        stats['net'] += net

        loader = GameplayLoader(OBS_VERSION, oracle=False, player_names=['human'],
                                trust_seed=False, always_include_kan_select=True,
                                augmented=False)
        per = loader.load_gz_log_files([path])
        last_shanten = None
        if per and per[0]:
            g = per[0][0]
            obs = np.stack(g.take_obs())
            acts = np.array(g.take_actions())
            masks = np.stack(g.take_masks())
            if len(obs):
                c = _hand_counts(obs[-1])
                nd = 4 - max(0, 14 - int(c.sum())) // 3
                last_shanten = shanten(c.tolist(), nd)
            for o, a, m in zip(obs, acts, masks):
                lab = teacher._choose(o, m)
                decisions['n'] += 1
                decisions['agree'] += int(lab == a)
                if a < 34 and lab < 34:
                    c = _hand_counts(o)
                    seen = _seen_counts(o)
                    nd = 4 - max(0, 14 - int(c.sum())) // 3
                    ca = c.copy(); ca[a] -= 1
                    cl = c.copy(); cl[lab] -= 1
                    sa, ua = ukeire(ca, nd, seen)
                    sl, ul = ukeire(cl, nd, seen)
                    decisions['discards'] += 1
                    if ua < ul:
                        decisions['worse'].append((ul - ua, path, c, a, lab, sa, ua, sl, ul))
                    elif ua > ul:
                        decisions['better'] += 1
                elif a >= 34 or lab >= 34:
                    decisions['calls'] += 1
                    decisions['call_diff'] += int(a != lab)

        rows.append((os.path.basename(path), wname, wdraws, net, last_shanten))

    print('=== 对局结果 ===')
    for name, wname, wdraws, net, sh in rows:
        wd = f'{wdraws} 巡' if wdraws is not None else '流局'
        shs = '?' if sh is None else str(sh)
        print(f'  {name}: winner={wname} ({wd})  你 {net:+6d}  最后向听={shs}')
    g = stats['games']
    print(f'\n共 {g} 局: 胜 {stats["win"]} / 负 {stats["lose"]} / 流局 {stats["draw"]}'
          f'  总净分 {stats["net"]:+d}  平均 {stats["net"] / g:+.0f}/局')

    d = decisions
    print('\n=== 决策质量（对比 heuristic_v2）===')
    print(f'  决策 {d["n"]} 次，一致率 {d["agree"] / max(d["n"], 1):.3f}')
    print(f'  弃牌 {d["discards"]} 次：进张更差 {len(d["worse"])}，更好 {d["better"]}')
    print(f'  非弃牌 {d["calls"]} 次：与 v2 不同 {d["call_diff"]} 次')
    if d['worse']:
        print('\n  进张损失最大的几手:')
        for diff, path, c, a, lab, sa, ua, sl, ul in sorted(d['worse'], key=lambda x: x[0], reverse=True)[:5]:
            print(f'    {os.path.basename(path)}: 你打 {TILE_NAMES[a]} (向听{sa},进张{ua}) '
                  f'vs v2 打 {TILE_NAMES[lab]} (向听{sl},进张{ul}) 差 {diff}')
            print(f'      手牌: {hand_str(c)}')


if __name__ == '__main__':
    main()
