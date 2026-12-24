"""One shard of training games: `self` (4x trainee) or `v2` (trainee vs 3x v2).

Usage: python -m ppo.generate KIND STATE SEED_START SEEDS KEY LOG_DIR TEMP
"""
import sys

from heuristic_v2 import RustHeuristicV2Engine
from libriichi.arena import OneVsThree
from ppo.policy import SamplingEngine, load_checkpoint


def main():
    kind, state, start, seeds, key, log_dir, temp = sys.argv[1:8]
    brain, policy, cfg = load_checkpoint(state)
    engine = SamplingEngine(brain, policy, cfg['control']['version'], float(temp))
    env = OneVsThree(disable_progress_bar=True, log_dir=log_dir)
    seed_start = (int(start), int(key, 0))
    if kind == 'self':
        env.self_play(engine, seed_start, int(seeds))
    else:
        env.py_vs_py_result(engine, RustHeuristicV2Engine('v2'), seed_start, int(seeds))


if __name__ == '__main__':
    main()
