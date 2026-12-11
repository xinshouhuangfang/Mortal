#!/usr/bin/env python3
"""Migrate legacy logs from the 6000/2000 scoring scale to the 6/2 scale.

Only `deltas` fields (hora / ryukyoku events) are rescaled; absolute scores
(e.g. the 25000 starting score in start_kyoku) are left untouched. A log is
considered legacy when any delta has |delta| >= 100, which cannot occur in the
new 6/2 scale.

Usage:
  python rescale_logs.py --dry-run logs play_human_logs
  python rescale_logs.py logs play_human_logs
  python rescale_logs.py /path/to/logdir ...
"""

import argparse
import glob
import gzip
import json
import os


def expand(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(glob.glob(os.path.join(p, '*.json.gz')))
            files.extend(glob.glob(os.path.join(p, '*.json')))
        else:
            files.extend(glob.glob(p))
    return sorted(set(files))


def read_log(path):
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_log(path, events):
    text = ''.join(
        json.dumps(ev, ensure_ascii=False, separators=(',', ':')) + '\n'
        for ev in events
    )
    if path.endswith('.gz'):
        tmp = path + '.tmp'
        with gzip.open(tmp, 'wt', compresslevel=9) as f:
            f.write(text)
        os.replace(tmp, path)
    else:
        with open(path, 'w') as f:
            f.write(text)


def rescale(events):
    changed = 0
    for ev in events:
        ds = ev.get('deltas')
        if isinstance(ds, list) and any(
            isinstance(d, int) and abs(d) >= 100 for d in ds
        ):
            ev['deltas'] = [int(round(d / 1000)) for d in ds]
            changed += 1
    return changed


def main():
    parser = argparse.ArgumentParser(description='把旧牌谱的 deltas 从 6000 缩放为 6')
    parser.add_argument('paths', nargs='+', help='目录或 glob')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    files = expand(args.paths)
    print(f'found {len(files)} log files')
    changed_files = 0
    changed_events = 0
    for path in files:
        try:
            events = read_log(path)
        except Exception as ex:
            print(f'  skip {path}: {ex}')
            continue
        n = rescale(events)
        if n:
            changed_files += 1
            changed_events += n
            if not args.dry_run:
                write_log(path, events)
    action = 'would rescale' if args.dry_run else 'rescaled'
    print(f'{action} {changed_files} files / {changed_events} events')


if __name__ == '__main__':
    main()
