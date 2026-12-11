import prelude

import numpy as np
import argparse
import torch
import secrets
import os
from model import Brain,CategoricalPolicy
from engine import MortalEngine
from libriichi.arena import OneVsThree
from config import config

def main():
    parser = argparse.ArgumentParser(description='挑战者 vs 冠军(1v3)')
    parser.add_argument('games', nargs='?', type=int, default=None,
                        help='对战局数(不传则用 config 中 1v3.games_per_iter 配置)')
    args = parser.parse_args()

    cfg = config['1v3']
    games_per_iter = args.games if args.games is not None else cfg['games_per_iter']
    seeds_per_iter = games_per_iter // 4
    iters = cfg['iters']
    log_dir = cfg['log_dir']

    from heuristic import HeuristicEngine
    from heuristic_v2 import HeuristicV2Engine
    from heuristic_v3 import HeuristicV3Engine

    def make_engine(ecfg, default_name):
        etype = ecfg.get('type', 'model')
        if etype in ('heuristic', 'heuristic_v2', 'heuristic_v3'):
            kwargs = dict(
                name = ecfg.get('name', default_name),
                use_calls = ecfg.get('use_calls', True),
                use_kan = ecfg.get('use_kan', True),
            )
            if etype == 'heuristic_v3':
                return HeuristicV3Engine(**kwargs)
            if etype == 'heuristic_v2':
                return HeuristicV2Engine(**kwargs)
            return HeuristicEngine(**kwargs)
        state = torch.load(ecfg['state_file'], weights_only=True, map_location=torch.device('cpu'))
        c = state['config']
        version = c['control'].get('version', 1)
        mortal = Brain(
            version = version,
            num_blocks = c['resnet']['num_blocks'],
            conv_channels = c['resnet']['conv_channels'],
            Norm = 'GN',
        ).eval()
        dqn = CategoricalPolicy().eval()
        mortal.load_state_dict(state['mortal'])
        dqn.load_state_dict(state['policy_net'])
        if ecfg.get('enable_compile', False):
            mortal.compile()
            dqn.compile()
        return MortalEngine(
            mortal,
            dqn,
            is_oracle = False,
            version = version,
            device = torch.device(ecfg['device']),
            enable_amp = ecfg.get('enable_amp', True),
            enable_rule_based_agari_guard = ecfg.get('enable_rule_based_agari_guard', True),
            name = ecfg.get('name', default_name),
            explore_rate = ecfg.get('explore_rate', 0),
        )

    if (key := cfg.get('seed_key', -1)) == -1:
        key = secrets.randbits(16)

    engine_cham = make_engine(cfg['champion'], 'champion')
    engine_chal = make_engine(cfg['challenger'], 'challenger')

    seed_start = 200
    for i, seed in enumerate(range(seed_start, seed_start + seeds_per_iter * iters, seeds_per_iter)):
        print('-' * 50)
        print('#', i)
        if cfg['challenger'].get('explore_rate', 0) > 0:
            print(f'challenger explores with rate {cfg["challenger"]["explore_rate"]}; '
                  f'logs are usable as training data (player name must match the trainer filter)')
        env = OneVsThree(
            disable_progress_bar = False,
            log_dir = log_dir,
        )
        detail = env.py_vs_py_detail(
            challenger = engine_chal,
            champion = engine_cham,
            seed_start = (seed, key),
            seed_count = seeds_per_iter,
        )
        games = len(detail)
        chal_wins = sum(1 for i, d in enumerate(detail) if d[i % 4] > 0)
        draws = sum(1 for d in detail if all(v == 0 for v in d))
        chal_delta = sum(d[i % 4] for i, d in enumerate(detail))
        chal_rate = chal_wins / games if games else 0.0
        print(f'challenger win_rate: {chal_rate:.6f}')
        print(f'challenger: games={games} wins={chal_wins} draws={draws} '
              f'avg_delta={chal_delta / games:+.0f} /game')

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
