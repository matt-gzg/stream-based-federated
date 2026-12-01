"""Moving-average metric curves for FISGD and ISGD.

Window defaults to 5000 interactions.

Modes
  python make_curves.py --model fisgd --stream test
  python make_curves.py --plot-only

Per-event histories are saved as compressed npz under graficos/, so the plots
can be regenerated without re-running the models.
"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

REPO = r'C:\Users\Matt\Desktop\estagio\stream-based-federated'
sys.path.insert(0, REPO)

import argparse
import math
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GRAF_DIR = os.path.join(REPO, 'graficos')
WINDOW = 5000
MAX_PLOT_POINTS = 5000

BEST_FISGD = dict(hidden_dim=200, reg=0.40, lr=0.12, iter=8, b_iter=1)
BEST_ISGD = dict(hidden_dim=180, reg=0.475, lr=0.11, iter=8, b_iter=1)

COLORS = {'fisgd': '#1f77b4', 'isgd': '#d62728'}
LABELS = {'fisgd': 'FISGD', 'isgd': 'ISGD'}


def history_path(model_name, stream_name):
    return os.path.join(GRAF_DIR, f'history_{model_name}_{stream_name}.npz')


def moving_average(values, window):
    """Centered-on-past moving average, growing window at the start."""
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    if n == 0:
        return v
    cumulative = np.concatenate(([0.0], np.cumsum(v)))
    idx = np.arange(1, n + 1)
    start = np.maximum(0, idx - window)
    return (cumulative[idx] - cumulative[start]) / (idx - start)


def run_fisgd(stream, stream_name):
    import fisgd_optimized as model

    cfg = BEST_FISGD
    model.hidden_dim = cfg['hidden_dim']
    model.reg_u = cfg['reg']
    model.reg_v = cfg['reg']
    model.lr = cfg['lr']
    model.iter = cfg['iter']
    model.b_iter = cfg['b_iter']
    model.k = 20
    model.aggregations = (
        24000 if stream_name == 'validation' else math.ceil(len(stream) / 20)
    )

    np.random.seed(42)
    users_init, items_global = model.init_global_model(model.train_data)
    items_global = model.train_batch(
        users_init, items_global, model.train_data, epochs=cfg['b_iter']
    )
    _, _, _, _, metrics = model.incremental_phase(
        items_global,
        stream,
        phase=stream_name.upper(),
        evaluate=True,
        collect_history=True,
        seen_history=model.train_data,
    )
    return metrics


def run_isgd(stream, stream_name):
    import isgd
    import isgd_grid

    cfg = BEST_ISGD
    isgd.hidden_dim = cfg['hidden_dim']
    isgd.reg_u = cfg['reg']
    isgd.reg_v = cfg['reg']
    isgd.lr = cfg['lr']
    isgd.iter = cfg['iter']
    isgd.k = 20

    np.random.seed(42)
    scale = 0.1 / np.sqrt(isgd.hidden_dim)
    users, items = {}, {}
    isgd_grid.train_batch(
        isgd.train_data, users, items, epochs=cfg['b_iter'], scale=scale
    )
    seen_online = {}
    for uid, item_id in isgd.train_data:
        seen_online.setdefault(uid, set()).add(item_id)

    return isgd.run_phase(
        stream,
        stream_name.upper(),
        evaluate=True,
        users=users,
        items=items,
        seen_online=seen_online,
        scale=scale,
        time_dataset=time.perf_counter(),
        collect_history=True,
    )


def run_model(model_name, stream_name, limit=0):
    import load_cache

    stream = getattr(load_cache, f'{stream_name}_data')
    if limit:
        stream = stream[:limit]

    runner = run_fisgd if model_name == 'fisgd' else run_isgd
    start = time.perf_counter()
    metrics = runner(stream, stream_name)
    elapsed = time.perf_counter() - start

    hit = np.asarray(metrics['hit_history'], dtype=np.int8)
    ndcg = np.asarray(metrics['ndcg_history'], dtype=np.float32)
    os.makedirs(GRAF_DIR, exist_ok=True)
    np.savez_compressed(history_path(model_name, stream_name), hit=hit, ndcg=ndcg)

    preds = metrics['total_predictions']
    print(
        f'{model_name} {stream_name}: events={hit.size} '
        f'HR@20={metrics["hits"] / preds:.6f} '
        f'NDCG@20={metrics["ndcg_sum"] / preds:.6f} '
        f'time={elapsed:.1f}s -> {history_path(model_name, stream_name)}',
        flush=True,
    )


def _downsample(curve, n):
    step = max(1, n // MAX_PLOT_POINTS)
    return np.arange(1, n + 1)[::step], curve[::step]


def plot_single(model_name, stream_name, window=WINDOW):
    path = history_path(model_name, stream_name)
    if not os.path.exists(path):
        print(f'missing {path}', flush=True)
        return
    data = np.load(path)
    hit = data['hit'].astype(np.float64)
    ndcg = data['ndcg'].astype(np.float64)
    hr = moving_average(hit, window)
    nd = moving_average(ndcg, window)
    x, hr_plot = _downsample(hr, hit.size)
    _, nd_plot = _downsample(nd, hit.size)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(x, hr_plot, color=COLORS[model_name], linewidth=1.2)
    axes[0].set_ylabel(f'HR@20 (janela {window})')
    axes[0].set_title(
        f'{LABELS[model_name]} — médias móveis ({stream_name}, '
        f'{hit.size:,} interações)'.replace(',', '.')
    )
    axes[0].grid(alpha=0.3)

    axes[1].plot(x, nd_plot, color=COLORS[model_name], linewidth=1.2)
    axes[1].set_ylabel(f'NDCG@20 (janela {window})')
    axes[1].set_xlabel('Interação')
    axes[1].grid(alpha=0.3)

    for axis, curve, name in ((axes[0], hr, 'HR'), (axes[1], nd, 'NDCG')):
        axis.axhline(curve.mean(), color='gray', linestyle='--', linewidth=0.9,
                     label=f'média global {name} = {curve.mean():.4f}')
        axis.legend(loc='upper right', fontsize=8)

    fig.tight_layout()
    out = os.path.join(GRAF_DIR, f'{model_name}_metricas_moveis_{stream_name}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'saved {out}', flush=True)


def plot_compare(stream_name, window=WINDOW):
    series = {}
    for model_name in ('fisgd', 'isgd'):
        path = history_path(model_name, stream_name)
        if not os.path.exists(path):
            print(f'missing {path}', flush=True)
            return
        data = np.load(path)
        hit = data['hit'].astype(np.float64)
        ndcg = data['ndcg'].astype(np.float64)
        series[model_name] = (
            hit.size,
            moving_average(hit, window),
            moving_average(ndcg, window),
        )

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for model_name, (n, hr, nd) in series.items():
        x, hr_plot = _downsample(hr, n)
        _, nd_plot = _downsample(nd, n)
        axes[0].plot(x, hr_plot, color=COLORS[model_name], linewidth=1.2,
                     label=f'{LABELS[model_name]} (final {hr[-1]:.4f})')
        axes[1].plot(x, nd_plot, color=COLORS[model_name], linewidth=1.2,
                     label=f'{LABELS[model_name]} (final {nd[-1]:.4f})')

    axes[0].set_ylabel(f'HR@20 (janela {window})')
    axes[0].set_title(
        f'FISGD × ISGD — médias móveis ({stream_name}, janela {window})'
    )
    axes[1].set_ylabel(f'NDCG@20 (janela {window})')
    axes[1].set_xlabel('Interação')
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(loc='upper right', fontsize=8)

    fig.tight_layout()
    out = os.path.join(GRAF_DIR, f'comparativo_metricas_moveis_{stream_name}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'saved {out}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['fisgd', 'isgd'])
    parser.add_argument('--stream', choices=['validation', 'test'],
                        default='test')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--window', type=int, default=WINDOW)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()

    os.makedirs(GRAF_DIR, exist_ok=True)

    if args.plot_only:
        for stream_name in ('validation', 'test'):
            for model_name in ('fisgd', 'isgd'):
                plot_single(model_name, stream_name, args.window)
            plot_compare(stream_name, args.window)
        return

    if not args.model:
        parser.error('--model is required unless --plot-only is used')

    run_model(args.model, args.stream, args.limit)
    plot_single(args.model, args.stream, args.window)
    if all(os.path.exists(history_path(m, args.stream))
           for m in ('fisgd', 'isgd')):
        plot_compare(args.stream, args.window)


if __name__ == '__main__':
    main()
