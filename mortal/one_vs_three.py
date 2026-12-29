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
    from heuristic_v2 import HeuristicV2Engine, RustHeuristicV2Engine
    from heuristic_v3 import HeuristicV3Engine

    def make_engine(ecfg, default_name):
        etype = ecfg.get('type', 'model')
        if etype in ('heuristic', 'heuristic_v2', 'heuristic_v3', 'heuristic_v2_rust'):
            kwargs = dict(
                name = ecfg.get('name', default_name),
                use_calls = ecfg.get('use_calls', True),
                use_kan = ecfg.get('use_kan', True),
            )
            if etype == 'heuristic_v3':
                return HeuristicV3Engine(**kwargs)
            if etype == 'heuristic_v2':
                return HeuristicV2Engine(**kwargs)
            if etype == 'heuristic_v2_rust':
                return RustHeuristicV2Engine(name=kwargs['name'])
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
        engine_class = MortalEngine
        if etype == 'search':
            from search import SearchEngine
            engine_class = SearchEngine
        return engine_class(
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

    total_games = 0
    total_wins = 0
    total_draws = 0
    total_chal_delta = 0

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
        results = env.py_vs_py_result(
            challenger = engine_chal,
            champion = engine_cham,
            seed_start = (seed, key),
            seed_count = seeds_per_iter,
        )
        games = len(results)
        chal_wins = sum(1 for i, (w, _) in enumerate(results) if w == i % 4)
        draws = sum(1 for (w, _) in results if w is None)
        cham_wins = games - chal_wins - draws
        chal_delta = sum(d[i % 4] for i, (_, d) in enumerate(results))
        chal_rate = chal_wins / games if games else 0.0
        print(f'challenger win_rate: {chal_rate:.6f}')
        print(f'challenger: games={games} wins={chal_wins} draws={draws} '
              f'net={chal_delta:+d} ({chal_delta / games:+.4f}/game)')
        print(f'champion:   games={games} wins={cham_wins} draws={draws} '
              f'net={-chal_delta:+d} ({-chal_delta / (3 * games):+.4f}/seat/game)')

        total_games += games
        total_wins += chal_wins
        total_draws += draws
        total_chal_delta += chal_delta

    if total_games:
        print('=' * 60)
        print(f'TOTAL: games={total_games} '
              f'challenger_wins={total_wins} '
              f'challenger_win_rate={total_wins / total_games:.6f} '
              f'draws={total_draws}')
        print(f'TOTAL: challenger net={total_chal_delta:+d} '
              f'({total_chal_delta / total_games:+.4f}/game)')
        print(f'TOTAL: champion net={-total_chal_delta:+d} '
              f'({-total_chal_delta / (3 * total_games):+.4f}/seat/game)')

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
