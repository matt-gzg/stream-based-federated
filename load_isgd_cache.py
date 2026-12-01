import os
import pickle

from params import dataset


dataset_name = dataset
if dataset_name.endswith('-isgd'):
    dataset_name = dataset_name
else:
    dataset_name = f'{dataset}-isgd'

current_path = os.path.dirname(os.path.abspath(__file__))
cache_path = os.path.join(current_path, f'{dataset_name}.pkl')

with open(cache_path, 'rb') as cache_file:
    cached_data = pickle.load(cache_file)

train_data = cached_data['train_data']
validation_data = cached_data['validation_data']
test_data = cached_data['test_data']
split_ratios = cached_data.get(
    'split_ratios',
    {'train': 0.1, 'validation': 0.1, 'test': 0.8},
)

user_id_list = cached_data['user_id_list']
item_id_list = cached_data['item_id_list']
user_id_map = cached_data['user_id_map']
item_id_map = cached_data['item_id_map']
