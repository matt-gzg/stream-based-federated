"""Merge privacy-sweep CSVs and plot the utility/privacy frontier.

Usage
  python dp_plot.py --cache 10-10-80 --stream validation
  python dp_plot.py --cache 20-80-0   --stream test

Reads every dp_results_<cache>_<stream>*.csv in logs/fisgd_dp, keeps the last
successful row per config_id, rewrites the canonical CSV, and saves:
  graficos/dp_hr_vs_sigma_<cache>_<stream>.png
  graficos/dp_ndcg_vs_sigma_<cache>_<stream>.png
  graficos/dp_hr_vs_eps_<cache>_<stream>.png
"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

REPO = r'C:\Users\Matt\Desktop\estagio\stream-based-federated'
sys.path.insert(0, REPO)

import argparse
import csv
import glob

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOG_DIR = os.path.join(REPO, 'logs', 'fisgd_dp')
GRAF_DIR = os.path.join(REPO, 'graficos')

COLORS = {'local': '#d62728', 'central': '#1f77b4'}
LABELS = {'local': 'DP local', 'central': 'DP central'}


def load_rows(cache, stream):
    pattern = os.path.join(LOG_DIR, f'dp_results_{cache}_{stream}*.csv')
    best = {}
    for path in sorted(glob.glob(pattern)):
        with open(path, newline='', encoding='utf-8') as handle:
            for row in csv.DictReader(handle):
                if not row.get('config_id'):
                    continue
                try:
                    cid = int(row['config_id'])
                except ValueError:
                    continue
                if row.get('status') != 'ok':
                    continue
                best[cid] = row
    return [best[cid] for cid in sorted(best)]


def to_float(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float('nan')


def write_canonical(rows, cache, stream):
    path = os.path.join(LOG_DIR, f'dp_results_{cache}_{stream}.csv')
    # Older files predate the `divisor` column, so take the union of keys.
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval='',
                                extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def series(rows, placement):
    points = []
    for row in rows:
        if row.get('placement') != placement:
            continue
        sigma = to_float(row, 'noise_scale')
        if sigma <= 0:
            continue
        points.append((sigma, to_float(row, 'hit_rate'),
                       to_float(row, 'ndcg'), to_float(row, 'eps_mean'),
                       to_float(row, 'eps_max')))
    points.sort(key=lambda p: p[0])
    return points


def baseline(rows):
    for row in rows:
        if row.get('tag') == 'baseline':
            return to_float(row, 'hit_rate'), to_float(row, 'ndcg')
    return None, None


def plot_metric(rows, cache, stream, metric, ylabel, filename):
    fig, axis = plt.subplots(figsize=(9, 5.5))
    base, _ = baseline(rows)
    if base is not None and base == base:
        axis.axhline(base, color='gray', linestyle='--', linewidth=1.0,
                     label=f'sem DP ({base:.4f})')
    for placement in ('local', 'central'):
        pts = series(rows, placement)
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] if metric == 'hr' else p[2] for p in pts]
        axis.plot(xs, ys, marker='o', markersize=5, linewidth=1.4,
                  color=COLORS[placement], label=LABELS[placement])
    axis.set_xscale('log')
    axis.set_xlabel('sigma (multiplicador de ruído, escala log)')
    axis.set_ylabel(ylabel)
    axis.set_title(f'FISGD + DP — {ylabel} ({cache}, {stream})')
    axis.grid(alpha=0.3, which='both')
    axis.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(GRAF_DIR, filename)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'saved {out}', flush=True)


def plot_frontier(rows, cache, stream):
    fig, axis = plt.subplots(figsize=(9, 5.5))
    base, _ = baseline(rows)
    if base is not None and base == base:
        axis.axhline(base, color='gray', linestyle='--', linewidth=1.0,
                     label=f'sem DP ({base:.4f})')
    for placement in ('local', 'central'):
        pts = series(rows, placement)
        if not pts:
            continue
        xs = [p[3] for p in pts]
        ys = [p[1] for p in pts]
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        axis.plot([xs[i] for i in order], [ys[i] for i in order],
                  marker='o', markersize=5, linewidth=1.4,
                  color=COLORS[placement], label=LABELS[placement])
    axis.set_xscale('log')
    axis.set_xlabel('epsilon (δ = 1e-5, usuário médio, escala log)')
    axis.set_ylabel('HR@20')
    axis.set_title(f'Fronteira utilidade × privacidade ({cache}, {stream})')
    axis.grid(alpha=0.3, which='both')
    axis.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(GRAF_DIR, f'dp_hr_vs_eps_{cache}_{stream}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'saved {out}', flush=True)


def print_table(rows):
    header = ('id', 'tag', 'place', 'sigma', 'HR', 'NDCG', 'eps_mean',
              'eps_max', 'sec')
    print(' | '.join(header))
    print(' | '.join('---' for _ in header))
    for row in rows:
        print(' | '.join([
            row.get('config_id', ''),
            row.get('tag', ''),
            row.get('placement', ''),
            f"{to_float(row, 'noise_scale'):g}",
            f"{to_float(row, 'hit_rate'):.6f}",
            f"{to_float(row, 'ndcg'):.6f}",
            f"{to_float(row, 'eps_mean'):.1f}",
            f"{to_float(row, 'eps_max'):.1f}",
            f"{to_float(row, 'elapsed_seconds'):.0f}",
        ]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', default='10-10-80')
    parser.add_argument('--stream', default='validation')
    args = parser.parse_args()

    os.makedirs(GRAF_DIR, exist_ok=True)
    rows = load_rows(args.cache, args.stream)
    if not rows:
        raise SystemExit('no successful rows found')

    path = write_canonical(rows, args.cache, args.stream)
    print(f'merged {len(rows)} configs -> {path}', flush=True)
    print_table(rows)

    plot_metric(rows, args.cache, args.stream, 'hr', 'HR@20',
                f'dp_hr_vs_sigma_{args.cache}_{args.stream}.png')
    plot_metric(rows, args.cache, args.stream, 'ndcg', 'NDCG@20',
                f'dp_ndcg_vs_sigma_{args.cache}_{args.stream}.png')
    plot_frontier(rows, args.cache, args.stream)


if __name__ == '__main__':
    main()
