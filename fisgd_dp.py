import os
import time
import zlib
import numpy as np
import logging
import matplotlib.pyplot as plt
from params import (
    aggregations,
    iter,
    b_iter,
    hidden_dim,
    k,
    lr,
    win,
    reg_u,
    reg_v,
    test_ratio,
    train_ratio,
    validation_ratio,
    progress_interval,
)
from load_cache import train_data, validation_data, test_data
from logs_paths import output_path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(process)d | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(
            output_path('fisgd_dp', 'fisgd_dp.log'),
            mode=os.environ.get('FISGD_DP_LOG_MODE', 'a'),
        ),
    ]
)
logger = logging.getLogger(__name__)

DP_CLIP_NORM = 1.0
DP_NOISE_SCALE = 0.1
# Upper bound used only to keep diverging updates finite. Stable configurations
# stay far below it, so it does not change their trajectory.
MAX_VECTOR_NORM = 10.0


def safe_vector(vector, max_norm=MAX_VECTOR_NORM):
    """Return a finite, norm-bounded version of `vector` (None if invalid)."""
    vector = np.asarray(vector, dtype=float)
    if not np.all(np.isfinite(vector)):
        return None
    norm = np.linalg.norm(vector)
    if norm > max_norm:
        return vector * (max_norm / norm)
    return vector


# --- Privacy layer ---------------------------------------------------------
# placement 'none'    -> no privacy mechanism (baseline)
# placement 'local'   -> each client clips and noises its own contribution
#                        before sending it (untrusted server)
# placement 'central' -> the server clips each contribution and adds a single
#                        noise vector to the aggregated item update
#
# The aggregation is a SUM of clipped contributions. Normalisation uses the
# public constant `divisor` and never the observed number of contributors:
# dividing by a data-dependent count is not post-processing and would break
# the sensitivity bound Delta = clip_norm. With divisor = 1 the mechanism is
# the TFF `SumFactory` primitive (sensitivity C, noise sigma*C).
PRIVACY = {
    'placement': 'none',
    'clip_norm': float('inf'),
    'noise_scale': 0.0,
    'noise_fraction': 1.0,
    'divisor': 1.0,
    'weighted': True,
    'normalize': 'public',
    'broadcast': True,
    'record': None,
    'seed': 42,
}


_noise_rng = np.random.default_rng(PRIVACY['seed'])


def configure_privacy(placement='none', clip_norm=float('inf'),
                      noise_scale=0.0, noise_fraction=1.0, divisor=1.0,
                      weighted=True, normalize='public', broadcast=True,
                      record=None, seed=42):
    """Set the privacy mechanism for the next run and reset the noise stream.

    `divisor` is a PUBLIC constant (a hyperparameter of the mechanism), never
    derived from the stream. It only rescales the step; sensitivity stays
    clip_norm / divisor and epsilon is unchanged.

    `weighted` keeps the original FISGD activity weight (the user's number of
    events in the round). With weighted=False each client contributes one
    clipped delta, the standard client-level DP form; the divisor can then be
    the public expected number of contributors instead of the activity sum.
    """
    global _noise_rng
    if placement not in ('none', 'local', 'central'):
        raise ValueError(f'unknown placement: {placement}')
    if noise_scale > 0 and not np.isfinite(clip_norm):
        raise ValueError('noise_scale > 0 requires a finite clip_norm')
    if not (divisor > 0 and np.isfinite(divisor)):
        raise ValueError('divisor must be a positive finite constant')
    if normalize not in ('public', 'observed'):
        raise ValueError(f'unknown normalize mode: {normalize}')
    PRIVACY.update(
        placement=placement,
        clip_norm=float(clip_norm),
        noise_scale=float(noise_scale),
        noise_fraction=float(noise_fraction),
        divisor=float(divisor),
        weighted=bool(weighted),
        normalize=normalize,
        broadcast=bool(broadcast),
        record=record,
        seed=int(seed),
    )
    _noise_rng = np.random.default_rng(seed)


def _clip_contribution(contribution):
    """Bound the L2 norm of one client contribution to the clip threshold."""
    clip = PRIVACY['clip_norm']
    if not np.isfinite(clip):
        return contribution
    norm = np.linalg.norm(contribution)
    if norm > clip:
        return contribution * (clip / norm)
    return contribution


def _noise_enabled(item_id):
    """Deterministic per-item decision, so every run protects the same items."""
    fraction = PRIVACY['noise_fraction']
    if fraction >= 1.0:
        return True
    if fraction <= 0.0:
        return False
    bucket = zlib.crc32(str(item_id).encode()) % 10000
    return bucket < int(fraction * 10000)


def _noise_vector():
    """Standard normal draw, scaled by the caller.

    Draws happen in a fixed order, so runs with different noise_scale consume
    the same underlying Z sequence (common random numbers). That turns the
    sigma sweep into a paired comparison even with a single model seed.
    """
    return _noise_rng.standard_normal(hidden_dim)


# Initialize the global model with random values for users and items.
def init_global_model(data):
    users = {}
    items_global = {}
    for uid, item_id in data:
        if uid not in users:
            users[uid] = np.random.normal(0, 0.1, hidden_dim)
        if item_id not in items_global:
            items_global[item_id] = np.random.normal(0, 0.1, hidden_dim)
    return users, items_global


def apply_gradient_updates(user_vector, item_vector):
    for _ in range(iter):
        error = 1.0 - np.dot(user_vector, item_vector)
        if not np.isfinite(error):
            break

        new_user_vector = user_vector + lr * (
            error * item_vector - reg_u * user_vector
        )
        new_item_vector = item_vector + lr * (
            error * new_user_vector - reg_v * item_vector
        )

        # Keep the model finite: if an update overflows, keep the last good
        # vectors instead of propagating inf/NaN through the whole run.
        new_user_vector = safe_vector(new_user_vector)
        new_item_vector = safe_vector(new_item_vector)
        if new_user_vector is None or new_item_vector is None:
            break

        user_vector = new_user_vector
        item_vector = new_item_vector

    return user_vector, item_vector


# Train the global model in batch
def train_batch(temp_users, items_global, train_data, epochs=b_iter):
    data = list(train_data)
    n = len(data)

    logger.info(f'[TRAIN-SERVER] starting | samples={n} | epochs={epochs}')
    train_start = time.perf_counter()

    for count in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        np.random.shuffle(data)

        for uid, item_id in data:
            pu = temp_users[uid]
            qi = items_global[item_id]

            new_pu, new_qi = apply_gradient_updates(pu, qi)
            temp_users[uid] = new_pu
            items_global[item_id] = new_qi

        logger.info(f'[TRAIN-SERVER] epoch {count}/{epochs} | Time={time.perf_counter() - epoch_start:.2f}s')

    logger.info(f'[TRAIN-SERVER] Finished | Time={time.perf_counter() - train_start:.2f}s')
    return items_global # Keep the items

# Sem uso ainda
def privatize_delta(delta, clip_norm=DP_CLIP_NORM, noise_scale=DP_NOISE_SCALE):
    """Clip and perturb one client update before it leaves the client."""
    norm = np.linalg.norm(delta)
    if norm > clip_norm:
        delta = delta * (clip_norm / norm)
    return delta + np.random.normal(0.0, noise_scale, size=delta.shape)


def collect_client_deltas(items_local, items_base, updated_items, item_users_updated, interact_count):
    client_deltas = []
    placement = PRIVACY['placement']
    noise_scale = PRIVACY['noise_scale']
    weighted = PRIVACY['weighted']
    for item_id in updated_items:
        for uid in item_users_updated[item_id]:
            delta = items_local[uid][item_id] - items_base[uid][item_id]
            # The DP mechanism acts on what the client sends. `weight` is the
            # original FISGD activity weight; with weighted=False the client
            # sends the plain delta (standard client-level DP).
            weight = interact_count[uid] if weighted else 1.0
            contribution = _clip_contribution(delta * weight)
            if PRIVACY['record'] is not None:
                PRIVACY['record'].append(float(np.linalg.norm(delta * weight)))
            if (placement == 'local' and noise_scale > 0
                    and _noise_enabled(item_id)):
                contribution = contribution + (
                    noise_scale * PRIVACY['clip_norm'] * _noise_vector()
                )
            client_deltas.append(
                {
                    "uid": uid,
                    "item_id": item_id,
                    "delta": delta,
                    "contribution": contribution,
                    "weight": weight,
                }
            )
    return client_deltas


# Aggregate client deltas into the global model.
def aggregate_deltas(
    items_global,
    items_local,
    items_base,
    client_deltas,
    updated_items,
):
    placement = PRIVACY['placement']
    noise_scale = PRIVACY['noise_scale']
    for item_id in updated_items:
        total_interacs = 0
        weighted_delta = np.zeros(hidden_dim)

        for update in client_deltas:
            if update["item_id"] != item_id:
                continue
            contribution = update["contribution"]
            if not np.all(np.isfinite(contribution)):
                continue
            weighted_delta += contribution
            total_interacs += update["weight"]

        # Central DP: one noise vector on the aggregated update. Its standard
        # deviation is sigma * C, matching the sensitivity of the clipped sum.
        if (placement == 'central' and noise_scale > 0
                and _noise_enabled(item_id)):
            weighted_delta = weighted_delta + (
                noise_scale * PRIVACY['clip_norm'] * _noise_vector()
            )

        if total_interacs > 0:
            # PUBLIC divisor keeps the sensitivity at clip_norm / divisor.
            # 'observed' divides by the contributor weight sum, which is only
            # valid if that sum is treated as public (relaxed threat model).
            if PRIVACY['normalize'] == 'observed':
                denominator = total_interacs
            else:
                denominator = PRIVACY['divisor']
            new_global = safe_vector(
                items_global[item_id] + weighted_delta / denominator
            )
            if new_global is not None:
                items_global[item_id] = new_global

    # Rebase each client delta. By default the local copy is kept (not
    # overwritten by the global model) so per-user personalization is not
    # destroyed at every aggregation; with broadcast=True the client adopts the
    # new global vector, reproducing the round-based FedAvg behaviour.
    broadcast = PRIVACY['broadcast']
    for update in client_deltas:
        uid = update["uid"]
        item_id = update["item_id"]
        if broadcast:
            local_vector = items_global[item_id].copy()
            items_local[uid][item_id] = local_vector.copy()
        else:
            local_vector = safe_vector(items_local[uid][item_id])
            if local_vector is None:
                local_vector = items_global[item_id].copy()
                items_local[uid][item_id] = local_vector
        items_base[uid][item_id] = local_vector.copy()

    return items_global, items_local, items_base

# Evaluate the hit rate and NDCG on the client using received candidates.
def evaluate_hit(candidate_items, user_id, user_vector, seen_online, item_id):
    eval_start = time.perf_counter()
    item_ids = list(candidate_items.keys())
    item_vectors = [candidate_items[iid] for iid in item_ids]
    scores = np.dot(np.stack(item_vectors), user_vector)

    seen = seen_online.get(user_id, set())
    if seen:
        seen_positions = [
            pos for pos, iid in enumerate(item_ids) if iid in seen
        ]
        scores[seen_positions] = -np.inf

    top_k = min(k, len(item_ids))
    ranked_positions = np.argsort(-scores)
    top_k_positions = ranked_positions[:top_k]
    top_k_items = {item_ids[pos] for pos in top_k_positions}
    hit = item_id in top_k_items

    if hit:
        item_position = int(np.where(ranked_positions[:top_k] == item_ids.index(item_id))[0][0])
        ndcg = 1.0 / np.log2(item_position + 2)
    else:
        ndcg = 0.0

    return hit, ndcg, time.perf_counter() - eval_start


def evaluate_hit_cached(
    item_ids,
    item_index,
    catalog_matrix,
    local_items,
    user_id,
    user_vector,
    seen_online,
    item_id,
):
    eval_start = time.perf_counter()
    scores = np.dot(catalog_matrix, user_vector)

    for local_id, local_vector in local_items.items():
        scores[item_index[local_id]] = np.dot(local_vector, user_vector)

    seen = seen_online.get(user_id, set())
    if seen:
        scores[[item_index[iid] for iid in seen if iid in item_index]] = -np.inf

    top_k = min(k, len(item_ids))
    target_position = item_index[item_id]
    # Only the top-k needs to be ordered. Partitioning is O(n) and sorting the
    # k candidates is O(k log k), instead of a full O(n log n) argsort.
    if top_k < len(scores):
        candidates = np.argpartition(-scores, top_k - 1)[:top_k]
    else:
        candidates = np.arange(len(scores))
    top_k_positions = candidates[np.argsort(-scores[candidates])]
    hit = bool(np.any(top_k_positions == target_position))

    if hit:
        item_position = int(np.flatnonzero(top_k_positions == target_position)[0])
        ndcg = 1.0 / np.log2(item_position + 2)
    else:
        ndcg = 0.0

    return hit, ndcg, time.perf_counter() - eval_start


def moving_average(values, window):
    values_array = np.asarray(values, dtype=float)
    cumulative = np.cumsum(values_array)
    cumulative[window:] -= cumulative[:-window]
    counts = np.minimum(np.arange(1, len(values) + 1), window)
    return (cumulative / counts).tolist()


def plot_metrics(hit_history, ndcg_history, window):
    if not hit_history:
        logger.info('[METRICS] no test observations; skipping plot')
        return None

    x_values = np.arange(1, len(hit_history) + 1)
    hit_average = moving_average(hit_history, window)
    ndcg_average = moving_average(ndcg_history, window)

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(x_values, hit_average, label=f'Hit Rate@{k}', linewidth=2)
    axis.plot(x_values, ndcg_average, label=f'NDCG@{k}', linewidth=2)
    axis.set_title(f'Moving average of test metrics (window={window})')
    axis.set_xlabel('Test interaction')
    axis.set_ylabel('Metric value')
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()

    plot_path = output_path('fisgd', 'fisgd_metrics.png')
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)
    logger.info(f'[METRICS] plot saved to {plot_path}')
    return plot_path


# Federated incremental training
def incremental_phase(
    items_global,
    event_stream,
    phase,
    state=None,
    evaluate=False,
    collect_history=True,
    seen_history=None,
):
    if state is None:
        state = {
            'users': {},
            'items_local': {},
            'items_base': {},
            'seen_online': {},
        }

    # Items observed before this stream (e.g. batch training data) must not be
    # recommended again, otherwise the metric rewards already-seen items.
    if seen_history is not None:
        for uid, item_id in seen_history:
            state['seen_online'].setdefault(uid, set()).add(item_id)

    users = state['users']
    items_local = state['items_local']
    items_base = state['items_base']
    seen_online = state['seen_online']
    interact_count = {}
    updated_items = set()
    item_users_updated = {}
    n = len(event_stream)
    aggregation_count = min(n, aggregations)
    agg_count = 0
    next_aggregation = ((n + aggregation_count - 1) // aggregation_count if aggregation_count > 0 else None)

    # Keep a snapshot for initializing newly observed local item states.
    items_global_copy = {iid: v.copy() for iid, v in items_global.items()}
    item_ids = list(items_global)
    item_index = {iid: index for index, iid in enumerate(item_ids)}
    catalog_matrix = np.stack([items_global[iid] for iid in item_ids])

    logger.info(
        f'[{phase}] starting | samples={n} | aggregations={aggregations} '
        f'| evaluate={evaluate}'
    )
    inc_start = time.perf_counter()
    hits = 0
    ndcg_sum = 0.0
    total_predictions = 0
    total_evaluation_time = 0.0
    hit_history = []
    ndcg_history = []

    for obs_count, (uid, item_id) in enumerate(event_stream, start=1):
        if uid not in users:
            users[uid] = np.random.normal(0, 0.1, hidden_dim)
            items_local[uid] = {}
            items_base[uid] = {}

        # New item
        if item_id not in items_global:
            # Initialize the new item in the global model first (the item cannot exist in the local model if it doesn't exist in the global model)
            items_global[item_id] = np.random.normal(0, 0.1, hidden_dim)
            items_global_copy[item_id] = items_global[item_id].copy()
            item_index[item_id] = len(item_ids)
            item_ids.append(item_id)
            catalog_matrix = np.vstack((catalog_matrix, items_global[item_id]))
        # A client stores an item locally only after interacting with it.
        if item_id not in items_local[uid]:
            base_item = items_global_copy[item_id].copy()
            items_base[uid][item_id] = base_item
            items_local[uid][item_id] = base_item.copy()

        pu = users[uid]
        qi = items_local[uid][item_id]

        if evaluate:
            hit, ndcg, evaluation_time = evaluate_hit_cached(
                item_ids,
                item_index,
                catalog_matrix,
                items_local[uid],
                uid,
                pu,
                seen_online,
                item_id,
            )
            if hit:
                hits += 1
            ndcg_sum += ndcg
            if collect_history:
                hit_history.append(int(hit))
                ndcg_history.append(ndcg)
            total_predictions += 1
            total_evaluation_time += evaluation_time
            if progress_interval > 0 and total_predictions % progress_interval == 0:
                logger.info(
                    f'[{phase}-METRIC] line={total_predictions}/{n} '
                    f'mean_hit_rate={hits / total_predictions:.6f} '
                    f'mean_ndcg={ndcg_sum / total_predictions:.6f}'
                )

        new_pu, new_qi = apply_gradient_updates(pu, qi)
        users[uid] = new_pu
        items_local[uid][item_id] = new_qi
        seen_online.setdefault(uid, set()).add(item_id)

        updated_items.add(item_id)
        interact_count[uid] = interact_count.get(uid, 0) + 1
        item_users_updated.setdefault(item_id, set()).add(uid)

        if progress_interval > 0 and obs_count % progress_interval == 0:
            logger.info(
                f'[{phase}] Progress | interactions={obs_count}/{n}'
                f' | users={len(users)} | items={len(items_global)}'
            )

        if next_aggregation is not None and obs_count >= next_aggregation:
            agg_count += 1
            agg_start = time.perf_counter()
            client_deltas = collect_client_deltas(
                items_local,
                items_base,
                updated_items,
                item_users_updated,
                interact_count,
            )
            # The server sees only anonymous, clipped and noisy item updates.
            items_global, items_local, items_base = aggregate_deltas(
                items_global,
                items_local,
                items_base,
                client_deltas,
                updated_items,
            )

            # Refresh only the entries that changed in this interval. A full
            # rebuild of both structures is O(catalog) per aggregation, which
            # is prohibitive when the stream is long and aggregations is high.
            for item_id in updated_items:
                vector = items_global[item_id]
                items_global_copy[item_id] = vector.copy()
                catalog_matrix[item_index[item_id]] = vector
            item_users_updated.clear()
            updated_items.clear()
            interact_count.clear()
            if agg_count % 1000 == 0 or agg_count == aggregation_count:
                logger.info(
                    f'[Agg {agg_count}/{aggregation_count} @obs={obs_count}] '
                    f'Time={time.perf_counter() - agg_start:.6f}s '
                    f'| items={len(items_global)}'
                )

            if agg_count < aggregation_count:
                next_aggregation = (((agg_count + 1) * n + aggregation_count - 1) // aggregation_count)

    if progress_interval > 0 and n % progress_interval != 0:
        logger.info(
            f'[{phase}] Progress | interactions={n}/{n}'
            f' | users={len(users)} | items={len(items_global)}'
        )

    logger.info(f'[{phase}] Finished | Time={time.perf_counter() - inc_start:.2f}s')
    if evaluate and total_predictions > 0:
        if progress_interval > 0 and total_predictions % progress_interval != 0:
            logger.info(
                f'[{phase}-METRIC] line={total_predictions}/{n} '
                f'mean_hit_rate={hits / total_predictions:.6f} '
                f'mean_ndcg={ndcg_sum / total_predictions:.6f}'
            )
        logger.info(f'HR@{k}: {hits / total_predictions:.4f}')
        logger.info(f'NDCG@{k}: {ndcg_sum / total_predictions:.4f}')
        logger.info(f'Evaluation Total Time: {total_evaluation_time:.4f}s')
        logger.info(
            f'Evaluation Avg Time: '
            f'{total_evaluation_time / total_predictions:.6f}s'
        )
    metrics = {
        'hit_history': hit_history,
        'ndcg_history': ndcg_history,
        'hits': hits,
        'ndcg_sum': ndcg_sum,
        'total_predictions': total_predictions,
    }
    return users, items_global, items_local, state, metrics

def main():
    np.random.seed(42)
    time_dataset = time.perf_counter()

    # 1. Init global model (server-only)
    users_init, items_global = init_global_model(train_data)
    items_global = train_batch(users_init, items_global, train_data, epochs=b_iter)

    # 2. Incremental validation with metrics
    users, items_global, _, _, metrics = incremental_phase(
        items_global,
        validation_data,
        phase='VALIDATION',
        evaluate=True,
        collect_history=True,
        seen_history=train_data,
    )
    plot_metrics(
        metrics['hit_history'],
        metrics['ndcg_history'],
        win,
    )

    logger.info(f'Total Time: {time.perf_counter() - time_dataset:.4f} seconds')
    logger.info(f'Total Users (incr): {len(users)} | Total Items (server): {len(items_global)}')

    return items_global


if __name__ == '__main__':
    logger.info(
        f'\n'
        f'hidden_dim: {hidden_dim} | reg_u: {reg_u} | reg_v: {reg_v} | '
        f'lr: {lr} | iter: {iter} | b_iter: {b_iter} | '
        f'win: {win}\n'
        f'Dataset ratios: train={train_ratio:.2%} | '
        f'validation={validation_ratio:.2%} | test={test_ratio:.2%}\n'
        f'Dataset size: {len(train_data) + len(validation_data) + len(test_data)} | '
        f'Train size: {len(train_data)} | '
        f'Validation size: {len(validation_data)} | '
        f'Test size: {len(test_data)}'
    )

    main()
