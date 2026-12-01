"""Privacy sweep for FISGD.

Simple design: fix the best hyperparameters, add Gaussian noise to the item
updates, vary the noise multiplier sigma, and measure HR / NDCG / time.

Placements
  none     -> baseline (no clip, no noise); must reproduce the non-private run
  local    -> each client clips and noises its own contribution
  central  -> the server clips each contribution and adds one noise vector

Usage
  python dp_sweep.py --ids 0,1,2 --out-suffix _a
  python dp_sweep.py --ids 0 --aggregations 24000      # equivalence check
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
import json
import math
import pickle
import time

import numpy as np

import fisgd_dp as model

CACHES = {
    '10-10-80': os.path.join(REPO, 'datasets', 'ml-32m.pkl'),
    '20-80-0': os.path.join(REPO, 'datasets', 'ml-32m-20-80-0.pkl'),
}
OUT_DIR = os.path.join(REPO, 'logs', 'fisgd_dp')

BEST = {
    'hidden_dim': 200,
    'reg': 0.40,
    'lr': 0.12,
    'iter': 8,
    'b_iter': 1,
    'interval': 20,
}

CLIP = 0.40          # ~p95 of the observed contribution norms
DIVISOR = 1.0        # PUBLIC constant: sum aggregation (TFF SumFactory)
DELTA = 1e-5
SEED = 42

# The noise vector has norm sigma * C * sqrt(hidden_dim) ~ 14.1 * sigma * C,
# while a clipped contribution has norm <= C. The utility cliff therefore sits
# around sigma ~ 0.01, not around sigma ~ 1.
SIGMAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.5, 1.0]

FIELDS = [
    'config_id', 'tag', 'mode', 'placement', 'clip_norm', 'noise_scale',
    'noise_fraction', 'divisor', 'weighted', 'broadcast', 'hit_rate', 'ndcg',
    'hits', 'predictions', 'elapsed_seconds', 'eps_mean', 'eps_p99',
    'eps_max', 'status', 'error',
]


def build_configs():
    configs = [
        dict(placement='none', clip_norm=float('inf'), noise_scale=0.0,
             tag='baseline'),
        dict(placement='central', clip_norm=CLIP, noise_scale=0.0,
             tag='clip-only'),
    ]
    for placement in ('local', 'central'):
        for sigma in SIGMAS:
            configs.append(dict(
                placement=placement, clip_norm=CLIP, noise_scale=sigma,
                tag=f'{placement}-s{sigma:g}',
            ))
    for idx, cfg in enumerate(configs):
        cfg['config_id'] = idx
    return configs


def eps_rdp(T, sigma, delta=DELTA):
    """(epsilon, delta)-DP via RDP for a Gaussian release with sens. C."""
    if sigma <= 0:
        return float('inf')
    best = float('inf')
    for alpha in (1.1, 1.25, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32,
                  48, 64, 96, 128, 256, 512):
        value = T * alpha / (2 * sigma * sigma) + math.log(1 / delta) / (alpha - 1)
        if value < best:
            best = value
    return best


def participation_counts(stream, interval):
    """Exact number of releases each user appears in.

    A release is one (round, item) pair, so a user who touches the same item
    twice inside one interval still counts once. np.unique keeps this cheap
    enough for the 3.67M test window (~200 MB peak instead of ~1.5 GB of
    Python sets).
    """
    events = np.asarray(stream, dtype=np.int64)
    rounds = np.arange(events.shape[0], dtype=np.int64) // interval
    keys = np.stack([events[:, 0], rounds, events[:, 1]], axis=1)
    unique = np.unique(keys, axis=0)
    _, counts = np.unique(unique[:, 0], return_counts=True)
    return counts.astype(float)


def run_config(cfg, batch, stream, aggregations, t_mean, t_p99, t_max,
               divisor=DIVISOR, mode='strict', broadcast=True):
    # relaxed: original weighted mean, count treated as public
    # strict : plain per-client sum with a public divisor (full DP)
    weighted = mode == 'relaxed'
    normalize = 'observed' if mode == 'relaxed' else 'public'
    model.hidden_dim = BEST['hidden_dim']
    model.reg_u = BEST['reg']
    model.reg_v = BEST['reg']
    model.lr = BEST['lr']
    model.iter = BEST['iter']
    model.b_iter = BEST['b_iter']
    model.aggregations = aggregations
    model.k = 20
    model.configure_privacy(
        placement=cfg['placement'],
        clip_norm=cfg['clip_norm'],
        noise_scale=cfg['noise_scale'],
        noise_fraction=1.0,
        divisor=divisor,
        weighted=weighted,
        normalize=normalize,
        broadcast=broadcast,
        seed=SEED,
    )

    np.random.seed(SEED)

    start = time.perf_counter()
    users_init, items_global = model.init_global_model(batch)
    items_global = model.train_batch(
        users_init, items_global, batch, epochs=BEST['b_iter']
    )
    _, _, _, _, metrics = model.incremental_phase(
        items_global,
        stream,
        phase=f"DP-{cfg['tag']}",
        evaluate=True,
        collect_history=False,
        seen_history=batch,
    )
    elapsed = time.perf_counter() - start

    preds = metrics['total_predictions']
    sigma = cfg['noise_scale']
    return {
        'config_id': cfg['config_id'],
        'tag': cfg['tag'],
        'placement': cfg['placement'],
        'clip_norm': cfg['clip_norm'],
        'noise_scale': sigma,
        'noise_fraction': 1.0,
        'divisor': divisor,
        'weighted': weighted,
        'broadcast': broadcast,
        'mode': mode,
        'hit_rate': metrics['hits'] / preds if preds else 0.0,
        'ndcg': metrics['ndcg_sum'] / preds if preds else 0.0,
        'hits': metrics['hits'],
        'predictions': preds,
        'elapsed_seconds': elapsed,
        'eps_mean': eps_rdp(t_mean, sigma),
        'eps_p99': eps_rdp(t_p99, sigma),
        'eps_max': eps_rdp(t_max, sigma),
        'status': 'ok',
        'error': '',
    }


def read_done(path):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            if row.get('status') == 'ok':
                done.add(int(row['config_id']))
    return done


def append_row(path, row):
    exists = os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ids', default='')
    parser.add_argument('--cache', default='10-10-80', choices=list(CACHES))
    parser.add_argument('--stream', default='validation',
                        choices=['validation', 'test'])
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--interval', type=int, default=BEST['interval'])
    parser.add_argument('--aggregations', type=int, default=0,
                        help='Override the aggregation-round count.')
    parser.add_argument('--out-suffix', default='')
    parser.add_argument('--divisor', type=float, default=DIVISOR,
                        help='PUBLIC normalisation constant B (never data-dependent).')
    parser.add_argument('--unweighted', action='store_true',
                        help='(legacy) same as --mode strict')
    parser.add_argument('--mode', default='strict',
                        choices=['relaxed', 'strict'],
                        help='relaxed = weighted mean, count public; '
                             'strict = per-client sum with public divisor.')
    parser.add_argument('--clip', type=float, default=CLIP,
                        help='L2 clip threshold C, calibrated per mode.')
    parser.add_argument('--no-broadcast', action='store_true',
                        help='Keep each client copy instead of resetting it to '
                             'the global vector (legacy behaviour).')
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    out_csv = os.path.join(
        OUT_DIR,
        f'dp_results_{args.cache}_{args.stream}{args.out_suffix}.csv',
    )

    configs = build_configs()
    if args.ids:
        wanted = {int(x) for x in args.ids.split(',') if x.strip()}
        configs = [c for c in configs if c['config_id'] in wanted]
    for cfg in configs:
        if cfg['placement'] != 'none':
            cfg['clip_norm'] = args.clip

    with open(CACHES[args.cache], 'rb') as handle:
        data = pickle.load(handle)
    batch = data['train_data']
    stream = data[args.stream + '_data']
    if not stream:
        raise SystemExit(
            f'cache {args.cache} has an empty {args.stream} window; '
            'choose another --stream'
        )
    if args.limit:
        stream = stream[:args.limit]

    aggregations = args.aggregations or max(
        1, math.ceil(len(stream) / args.interval)
    )

    counts = participation_counts(stream, args.interval)
    t_mean = float(np.mean(counts))
    t_p99 = float(np.percentile(counts, 99))
    t_max = float(np.max(counts))

    print(
        f'cache={args.cache} stream={args.stream} events={len(stream)} '
        f'batch={len(batch)} aggregations={aggregations} '
        f'interval={args.interval} divisor={args.divisor:g} '
        f'broadcast={not args.no_broadcast} '
        f'T mean={t_mean:.1f} p99={t_p99:.0f} max={t_max:.0f}',
        flush=True,
    )

    done = read_done(out_csv)
    for cfg in configs:
        if cfg['config_id'] in done:
            print(f"skip {cfg['config_id']} {cfg['tag']}", flush=True)
            continue
        print(f"run  {cfg['config_id']} {cfg['tag']}", flush=True)
        try:
            row = run_config(
                cfg, batch, stream, aggregations, t_mean, t_p99, t_max,
                args.divisor, args.mode, not args.no_broadcast,
            )
        except Exception as exc:
            row = {field: '' for field in FIELDS}
            row.update(
                config_id=cfg['config_id'], tag=cfg['tag'],
                mode=args.mode, placement=cfg['placement'],
                clip_norm=cfg['clip_norm'], noise_scale=cfg['noise_scale'],
                noise_fraction=1.0, divisor=args.divisor,
                weighted=args.mode == 'relaxed',
                broadcast=args.broadcast,
                status='error', error=repr(exc),
            )
        append_row(out_csv, row)
        print('RESULT ' + json.dumps(row, sort_keys=True, default=str),
              flush=True)


if __name__ == '__main__':
    main()
