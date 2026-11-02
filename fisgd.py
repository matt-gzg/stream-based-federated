import time
import numpy as np
import logging
from params import *
from load_cache import train_data, test_data
from logs_paths import output_path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(output_path('fisgd', 'fisgd.log'), mode='w'),
    ]
)
logger = logging.getLogger(__name__)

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

            err = 1.0 - np.dot(pu, qi)

            new_pu = pu + lr * (err * qi - reg_u * pu)
            new_qi = qi + lr * (err * new_pu - reg_v * qi)
            temp_users[uid] = new_pu
            items_global[item_id] = new_qi

        logger.info(f'[TRAIN-SERVER] epoch {count}/{epochs} | Time={time.perf_counter() - epoch_start:.2f}s')

    logger.info(f'[TRAIN-SERVER] Finished | Time={time.perf_counter() - train_start:.2f}s')
    return items_global # Keep the items

# FedAvg for the global model
def aggregate_fedavg(items_global, items_local, interact_count, updated_items, item_users_updated, item_users_all):
    for item_id in updated_items:
        total_interacs = 0
        weighted_sum = np.zeros(hidden_dim)

        for uid in item_users_updated[item_id]:
            n = interact_count[uid]
            weighted_sum += (n * items_local[uid][item_id])
            total_interacs += n

        if total_interacs > 0:
            items_global[item_id] = weighted_sum / total_interacs

    # Synchronize the complete global model with every existing client.
    for uid in items_local:
        items_local[uid] = {
            item_id: item_vector.copy()
            for item_id, item_vector in items_global.items()
        }

    return items_global, items_local

# Evaluate the hit rate and NDCG
def evaluate_hit(items_global, items_local, user_id, user_vector, seen_online, item_id):
    eval_start = time.perf_counter()
    item_ids = list(items_global.keys())
    item_vectors = [
        items_local[user_id][iid] if iid in items_local[user_id]
        else items_global[iid]
        for iid in item_ids
    ]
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


# Federated incremental training
def test_incremental(items_global, test_data):
    users = {}
    items_local = {}
    seen_online = {}
    interact_count = {}
    updated_items = set()
    item_users_updated = {}
    item_users_all = {}

    n = len(test_data)
    aggregation_count = min(n, aggregations)
    agg_count = 0
    next_aggregation = ((n + aggregation_count - 1) // aggregation_count if aggregation_count > 0 else None)

    # Create a copy of the global model to be used for local updates, ensuring that the global model remains unchanged until the next agg step
    items_global_copy = {iid: v.copy() for iid, v in items_global.items()}

    logger.info(f'[INCREMENTAL] starting | samples={n} | aggregations={aggregations}')
    inc_start = time.perf_counter()
    hits = 0
    ndcg_sum = 0.0
    total_predictions = 0
    total_evaluation_time = 0.0

    for obs_count, (uid, item_id) in enumerate(test_data, start=1):
        if uid not in users:
            users[uid] = np.random.normal(0, 0.1, hidden_dim)
            items_local[uid] = {iid: v.copy() for iid, v in items_global_copy.items()}

        # New item
        if item_id not in items_global:
            # Initialize the new item in the global model first (the item cannot exist in the local model if it doesn't exist in the global model)
            items_global[item_id] = np.random.normal(0, 0.1, hidden_dim)
            items_global_copy[item_id] = items_global[item_id].copy()
        if item_id not in items_local[uid]:
            items_local[uid][item_id] = items_global_copy[item_id].copy()

        pu = users[uid]
        qi = items_local[uid][item_id]

        hit, ndcg, evaluation_time = evaluate_hit(
            items_global, items_local, uid, pu, seen_online, item_id
        )
        if hit:
            hits += 1
        ndcg_sum += ndcg
        total_predictions += 1
        total_evaluation_time += evaluation_time

        err = 1.0 - np.dot(pu, qi)

        new_pu = pu + lr * (err * qi - reg_u * pu)
        new_qi = qi + lr * (err * new_pu - reg_v * qi)
        users[uid] = new_pu
        items_local[uid][item_id] = new_qi
        seen_online.setdefault(uid, set()).add(item_id)

        updated_items.add(item_id)
        interact_count[uid] = interact_count.get(uid, 0) + 1
        item_users_updated.setdefault(item_id, set()).add(uid)
        item_users_all.setdefault(item_id, set()).add(uid)

        if next_aggregation is not None and obs_count >= next_aggregation:
            agg_count += 1
            agg_start = time.perf_counter()
            aggregate_fedavg(items_global, items_local, interact_count, updated_items,
                             item_users_updated, item_users_all)

            # Update the snapshot used to initialize clients in the next interval
            items_global_copy = {iid: vector.copy() for iid, vector in items_global.items()}
            item_users_updated.clear()
            updated_items.clear()
            interact_count.clear()
            logger.info(f'[Agg {agg_count}/{aggregation_count} @obs={obs_count}] Time={time.perf_counter() - agg_start:.6f}s | items={len(items_global)}')

            if agg_count < aggregation_count:
                next_aggregation = (((agg_count + 1) * n + aggregation_count - 1) // aggregation_count)

    logger.info(f'[INCREMENTAL] Finished | Time={time.perf_counter() - inc_start:.2f}s')
    if total_predictions > 0:
        logger.info(f'HR@{k}: {hits / total_predictions:.4f}')
        logger.info(f'NDCG@{k}: {ndcg_sum / total_predictions:.4f}')
        logger.info(f'Evaluation Total Time: {total_evaluation_time:.4f}s')
        logger.info(
            f'Evaluation Avg Time: '
            f'{total_evaluation_time / total_predictions:.6f}s'
        )
    return users, items_global, items_local


def main():
    np.random.seed(42)
    time_dataset = time.perf_counter()

    # 1. Init global model (server-only)
    users_init, items_global = init_global_model(train_data)
    items_global = train_batch(users_init, items_global, train_data, epochs=b_iter)

    # 2. Incremental training
    users, items_global, _ = test_incremental(items_global, test_data)

    logger.info(f'Total Time: {time.perf_counter() - time_dataset:.4f} seconds')
    logger.info(f'Total Users (incr): {len(users)} | Total Items (server): {len(items_global)}')

    return items_global


if __name__ == '__main__':
    logger.info(
        f'\n'
        f'hidden_dim: {hidden_dim} | reg_u: {reg_u} | reg_v: {reg_v} | lr: {lr} | b_iter: {b_iter}\n'
        f'Train size: {len(train_data)}'
    )

    main()

"""
Pontos de questão:
- Fazer um dichai_full e copiar todos os itens do servidor mesmo ou guardar apenas os itens que o cliente interagiu e usar o fallback para os outros (meio que estamos fazendo o meio termo disso, mas também faz um pouco de sentido, já que satisfaz o fluxo do cliente receber o modelo no estado atual quando entra no sistema e após a agregação também)
"""