"""Run saved configurations sequentially, preserving logs and loss CSVs.

Usage: python scripts/run_experiments.py [experiment ...] [--seed 0]
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = ['real_only', 'synth_only', 'mix200', 'mix100', 'mix100_flip', 'mix100_fda',
            'mix100_fda_real3', 'mix100_fda_real3_800']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*', default=DEFAULTS)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    logs = ROOT / 'work/logs'
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, YOLO_CONFIG_DIR=str(ROOT / 'work/ultralytics'), PYTHONUTF8='1')
    for name in args.names:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            parser.error(f'Invalid experiment name: {name}')
        print(f'Training {name}, seed {args.seed}. Logs: work/logs/{name}.*.log', flush=True)
        with (logs / f'{name}.stdout.log').open('w', encoding='utf-8') as out, \
                (logs / f'{name}.stderr.log').open('w', encoding='utf-8') as err:
            subprocess.run([sys.executable, '-u', 'scripts/lab.py', 'train', name, '--seed', str(args.seed)],
                           cwd=ROOT, env=env, stdout=out, stderr=err, check=True)
        history = ROOT / 'work/runs' / name / 'results.csv'
        if history.is_file():
            shutil.copy2(history, ROOT / 'results' / f'{name}_loss.csv')
        print(f'Completed {name}', flush=True)
    subprocess.run([sys.executable, 'scripts/lab.py', 'compare'], cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
