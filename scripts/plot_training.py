"""Plot submitted loss histories and AP50 results without changing the lab protocol."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def main():
    histories = sorted(RESULTS.glob('*_loss.csv'))
    if not histories:
        raise SystemExit('No loss histories. Run scripts/run_experiments.py first.')
    fig, axes = plt.subplots(len(histories), 1, figsize=(10, 2.8 * len(histories)), squeeze=False)
    summary = []
    for path, (ax,) in zip(histories, axes):
        with path.open(encoding='utf-8-sig') as stream:
            rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(stream)]
        epochs = [int(row['epoch']) for row in rows]
        name = path.stem.removesuffix('_loss')
        keys = [key for key in rows[0] if key.startswith('train/') and key.endswith('_loss')]
        for key in keys:
            values = np.array([float(row[key]) for row in rows])
            if not np.isfinite(values).all():
                raise ValueError(f'{name}: non-finite values in {key}')
            if np.max(np.abs(values)) == 0:
                continue
            ax.plot(epochs, values, linewidth=1, alpha=0.8, label=key.removeprefix('train/'))
            window = max(1, min(10, len(rows) // 5))
            first, last = float(values[:window].mean()), float(values[-window:].mean())
            summary.append([name, len(rows), key, window, round(first, 5), round(last, 5),
                            round(100 * (last - first) / first, 2) if first else ''])
        ax.set(title=f'{name} ({len(rows)} epochs)', xlabel='Epoch', ylabel='Training loss (log scale)', yscale='log')
        ax.grid(alpha=0.2)
        ax.legend(loc='upper right', fontsize=8)
    fig.suptitle('Training loss history (validation during training uses training images)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(RESULTS / 'training_loss.png', dpi=150)
    plt.close(fig)
    with (RESULTS / 'convergence.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['name', 'epochs', 'loss', 'window_epochs', 'first_mean', 'last_mean', 'change_percent'])
        writer.writerows(summary)
    records = []
    for history in histories:
        path = history.with_name(history.name.replace('_loss.csv', '.json'))
        records.append(json.loads(path.read_text(encoding='utf-8')))
    records.sort(key=lambda r: r['metrics']['test_real']['all']['ap50'], reverse=True)
    names = [r['name'] for r in records]
    positions = np.arange(len(records))
    fig, ax = plt.subplots(figsize=(max(8, len(records) * 1.3), 5))
    for offset, split, color in [(-0.2, 'test_real', '#2563eb'), (0.2, 'test_synth', '#ea580c')]:
        bars = ax.bar(positions + offset, [r['metrics'][split]['all']['ap50'] for r in records],
                      width=0.38, label=split, color=color)
        ax.bar_label(bars, fmt='%.1f', fontsize=9, padding=3)
    ax.set(xticks=positions, xticklabels=names, ylabel='AP50 (0-100)', ylim=(0, 105),
           title='AP50 on the fixed real and synthetic comparison sets')
    ax.tick_params(axis='x', labelrotation=20)
    ax.legend()
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RESULTS / 'ap50_comparison.png', dpi=160)
    plt.close(fig)
    print('Saved training_loss.png, convergence.csv, ap50_comparison.png')


if __name__ == '__main__':
    main()
