"""One shard of greedy evaluation with the released inference settings.

Usage: python -m ppo.evaluate STATE OPPONENT SEED_START KEY SEEDS OUT_JSON
OPPONENT is `v2` or a checkpoint path. Setting any of REF_TTA / WAIT_GUARD /
PON_GUARD / FAN_GUARD to 0 disables that part of the inference pipeline.
"""
import json
import os
import sys

import numpy as np

from engine import MortalEngine
from heuristic_v2 import RustHeuristicV2Engine
from libriichi.arena import OneVsThree
from ppo.policy import DEVICE, load_checkpoint


def load_engine(path, name):
    brain, policy, cfg = load_checkpoint(path)
    on = lambda key: os.environ.get(key, '1') == '1'
    return MortalEngine(brain, policy, is_oracle=False, version=cfg['control']['version'],
                        device=DEVICE, enable_amp=True, name=name,
                        enable_reflection_tta=on('REF_TTA'),
                        enable_wait_guard=on('WAIT_GUARD'),
                        enable_pon_guard=on('PON_GUARD'),
                        enable_fan_guard=on('FAN_GUARD'))


def main():
    state, opponent, start, key, seeds, out = sys.argv[1:7]
    start = int(start); key = int(key, 0); seeds = int(seeds)
    challenger = load_engine(state, 'challenger')
    champion = RustHeuristicV2Engine('v2') if opponent == 'v2' else load_engine(opponent, 'champion')
    res = OneVsThree(disable_progress_bar=True).py_vs_py_result(
        challenger, champion, (start, key), seeds)
    win = np.zeros(seeds); dec = np.zeros(seeds); net = np.zeros(seeds)
    for i, (winner, delta) in enumerate(res):
        s, seat = divmod(i, 4)
        win[s] += winner == seat
        dec[s] += winner is not None
        net[s] += delta[seat]
    with open(out, 'w') as f:
        json.dump({'seed_start': start, 'key': key, 'seeds': seeds,
                   'win': (win / 4).tolist(), 'net': (net / 4).tolist(),
                   'dec': (dec / 4).tolist()}, f)


if __name__ == '__main__':
    main()
