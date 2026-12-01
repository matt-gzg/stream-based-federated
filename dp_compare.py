"""Compare the two aggregation modes (relaxed vs strict).

relaxed: weighted mean, contributor weight sum treated as public
strict : per-client sum with a public divisor (full DP)

Reads logs/fisgd_dp/dp_results_<cache>_<stream>_<mode>_w*.csv, keeps the last
successful row per (mode, config_id), writes a consolidated CSV and plots
HR x sigma and HR x epsilon with four series (mode x placement).

Usage
  python dp_compare.py --cache 10-10-80 --stream validation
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

STYLE = {
    ('relaxed', 'local'): ('#1f77b4', '-', 'relaxado · local'),
    ('relaxed', 'central'): ('#1f77b4', '--', 'relaxado · central'),
    ('strict', 'local'): ('#d62728', '-', 'estrito · local'),
    ('strict', 'central'): ('#d62728', '--', 'estrito · central'),
}
BASELINE_TAG = {'relaxed': '#1f77b4', 'strict': '#d62728'}


def load_rows(cache, stream, modes):
    rows = {}
    for mode in modes:
        pattern = os.path.join(
            LOG_DIR, f'dp_results_{cache}_{stream}_{mode}_w*.csv'
        )
        for path in sorted(glob.glob(pattern)):
            with open(path, newline='', encoding='utf-8') as handle:
                for row in csv.DictReader(handle):
                    if row.get('status') != 'ok':
                        continue
                    try:
                        cid = int(row['config_id'])
                    except (KeyError, TypeError, ValueError):
                        continue
                    rows[(mode, cid)] = row
    return rows


def fnum(row, key, default=float('nan')):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def series(rows, mode, placement, metric):
    points = []
    for (m, cid), row in rows.items():
        if m != mode or row.get('placement') != placement:
            continue
        sigma = fnum(row, 'noise_scale', 0.0)
        if sigma <= 0:
            continue
        y = fnum(row, 'hit_rate') if metric == 'hr' else fnum(row, 'ndcg')
        points.append((sigma, y, fnum(row, 'eps_mean'), fnum(row, 'eps_max')))
    points.sort(key=lambda p: p[0])
    return points


def baselines(rows):
    out = {}
    for (mode, cid), row in rows.items():
        if row.get('tag') == 'baseline':
            out[mode] = fnum(row, 'hit_rate')
        if row.get('tag') == 'clip-only':
            out.setdefault(mode + '_clip', fnum(row, 'hit_rate'))
    return out


def write_csv(rows, cache, stream):
    path = os.path.join(LOG_DIR, f'dp_results_{cache}_{stream}_by_mode.csv')
    ordered = [rows[key] for key in sorted(rows)]
    fields = []
    for row in ordered:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval='',
                                extrasaction='ignore')
        writer.writeheader()
        writer.writerows(ordered)
    return path


def plot_metric(rows, cache, stream, metric, ylabel, filename, logx=True):
    fig, axis = plt.subplots(figsize=(9.5, 5.8))
    base = baselines(rows)
    for mode in ('relaxed', 'strict'):
        value = base.get(mode)
        if value is not None and value == value:
            axis.axhline(value, color=BASELINE_TAG[mode], linestyle=':',
                         linewidth=1.0, alpha=0.7,
                         label=f'{mode} sem DP ({value:.4f})')
    for (mode, placement), (color, ls, label) in STYLE.items():
        pts = series(rows, mode, placement, metric)
        if not pts:
            continue
        axis.plot([p[0] for p in pts], [p[1] for p in pts],
                  color=color, linestyle=ls, marker='o', markersize=4.5,
                  linewidth=1.4, label=label)
    if logx:
        axis.set_xscale('log')
    axis.set_xlabel('sigma (escala log)')
    axis.set_ylabel(ylabel)
    axis.set_title(f'FISGD + DP — {ylabel} ({cache}, {stream})')
    axis.grid(alpha=0.3, which='both')
    axis.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    out = os.path.join(GRAF_DIR, filename)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'saved {out}', flush=True)


def plot_frontier(rows, cache, stream):
    fig, axis = plt.subplots(figsize=(9.5, 5.8))
    base = baselines(rows)
    for mode in ('relaxed', 'strict'):
        value = base.get(mode)
        if value is not None and value == value:
            axis.axhline(value, color=BASELINE_TAG[mode], linestyle=':',
                         linewidth=1.0, alpha=0.7,
                         label=f'{mode} sem DP ({value:.4f})')
    for (mode, placement), (color, ls, label) in STYLE.items():
        pts = series(rows, mode, placement, 'hr')
        if not pts:
            continue
        pts.sort(key=lambda p: p[2])
        axis.plot([p[2] for p in pts], [p[1] for p in pts],
                  color=color, linestyle=ls, marker='o', markersize=4.5,
                  linewidth=1.4, label=label)
    axis.set_xscale('log')
    axis.set_xlabel('epsilon (δ = 1e-5, usuário médio, escala log)')
    axis.set_ylabel('HR@20')
    axis.set_title(f'Fronteira utilidade × privacidade — 2 hipóteses '
                   f'({cache}, {stream})')
    axis.grid(alpha=0.3, which='both')
    axis.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    out = os.path.join(GRAF_DIR, f'dp_frontier_2modes_{cache}_{stream}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'saved {out}', flush=True)


def print_table(rows):
    header = ('mode', 'id', 'tag', 'place', 'C', 'sigma', 'HR', 'NDCG',
              'eps_mean', 'eps_max')
    print(' | '.join(header))
    print(' | '.join('---' for _ in header))
    for key in sorted(rows):
        row = rows[key]
        print(' | '.join([
            key[0], str(key[1]), row.get('tag', ''), row.get('placement', ''),
            f"{fnum(row, 'clip_norm'):g}", f"{fnum(row, 'noise_scale'):g}",
            f"{fnum(row, 'hit_rate'):.6f}", f"{fnum(row, 'ndcg'):.6f}",
            f"{fnum(row, 'eps_mean'):.1f}", f"{fnum(row, 'eps_max'):.1f}",
        ]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', default='10-10-80')
    parser.add_argument('--stream', default='validation')
    parser.add_argument('--modes', default='relaxed,strict')
    args = parser.parse_args()

    os.makedirs(GRAF_DIR, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    rows = load_rows(args.cache, args.stream, modes)
    if not rows:
        raise SystemExit('no successful rows found')

    path = write_csv(rows, args.cache, args.stream)
    print(f'{len(rows)} configs -> {path}')
    print_table(rows)

    plot_metric(rows, args.cache, args.stream, 'hr', 'HR@20',
                f'dp_hr_vs_sigma_2modes_{args.cache}_{args.stream}.png')
    plot_metric(rows, args.cache, args.stream, 'ndcg', 'NDCG@20',
                f'dp_ndcg_vs_sigma_2modes_{args.cache}_{args.stream}.png')
    plot_frontier(rows, args.cache, args.stream)


if __name__ == '__main__':
    main()
