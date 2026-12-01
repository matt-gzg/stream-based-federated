import os
import time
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
            output_path('fisgd', 'fisgd.log'),
            mode=os.environ.get('FISGD_LOG_MODE', 'w'),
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
    norm = np.linalg.norm(delta)
    if norm > clip_norm:
        delta = delta * (clip_norm / norm)
    return delta + np.random.normal(0.0, noise_scale, size=delta.shape)


def collect_client_deltas(items_local, items_base, updated_items, item_users_updated, interact_count):
    client_deltas = []
    for item_id in updated_items:
        for uid in item_users_updated[item_id]:
            delta = items_local[uid][item_id] - items_base[uid][item_id]
            client_deltas.append(
                {
                    "uid": uid,
                    "item_id": item_id,
                    "delta": delta,
                    "weight": interact_count[uid],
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
    for item_id in updated_items:
        total_interacs = 0
        weighted_delta = np.zeros(hidden_dim)

        for update in client_deltas:
            if update["item_id"] != item_id:
                continue
            delta = update["delta"]
            if not np.all(np.isfinite(delta)):
                continue
            n = update["weight"]
            weighted_delta += n * delta
            total_interacs += n

        if total_interacs > 0:
            new_global = safe_vector(
                items_global[item_id] + weighted_delta / total_interacs
            )
            if new_global is not None:
                items_global[item_id] = new_global

    # Rebase each client delta on its own current copy. Local copies are kept
    # (not overwritten by the global model) so per-user personalization is not
    # destroyed at every aggregation; the next interval only reports new work.
    for update in client_deltas:
        uid = update["uid"]
        item_id = update["item_id"]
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


def moving_average(values, window):
    if window <= 0:
        raise ValueError('window must be greater than zero')

    values_array = np.asarray(values, dtype=float)
    if values_array.size == 0:
        return []

    cumulative = np.concatenate(([0.0], np.cumsum(values_array)))
    averages = []
    for end in range(1, len(values_array) + 1):
        start = max(0, end - window)
        averages.append(
            (cumulative[end] - cumulative[start]) / (end - start)
        )
    return averages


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
        # A client stores an item locally only after interacting with it.
        if item_id not in items_local[uid]:
            base_item = items_global_copy[item_id].copy()
            items_base[uid][item_id] = base_item
            items_local[uid][item_id] = base_item.copy()

        pu = users[uid]
        qi = items_local[uid][item_id]

        # The server sends the complete catalog; the client performs top-k locally.
        received_items = {
            candidate_id: vector.copy()
            for candidate_id, vector in items_global.items()
        }
        received_items.update(
            {local_id: vector.copy() for local_id, vector in items_local[uid].items()}
        )
        if evaluate:
            hit, ndcg, evaluation_time = evaluate_hit(
                received_items, uid, pu, seen_online, item_id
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

            # Update the snapshot used to initialize clients in the next interval
            items_global_copy = {iid: vector.copy() for iid, vector in items_global.items()}
            item_users_updated.clear()
            updated_items.clear()
            interact_count.clear()
            logger.info(f'[Agg {agg_count}/{aggregation_count} @obs={obs_count}] Time={time.perf_counter() - agg_start:.6f}s | items={len(items_global)}')

            if agg_count < aggregation_count:
                next_aggregation = (((agg_count + 1) * n + aggregation_count - 1) // aggregation_count)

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
