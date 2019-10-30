from hireme.preprocessing_data.ner_data import read_raw_data
import numpy as np


def create_data(params):
    all_data = read_raw_data(params['data_file'], params['sequence_lengths'])
    np.random.seed(params['random_seed'])
    test_indexes = set(np.random.choice(len(all_data), int(params['test_rate'] * len(all_data)), replace=False))

    train_indexes = set(range(len(all_data))) - set(test_indexes)
    train_data = [all_data[i] for i in range(len(all_data)) if i in train_indexes]
    test_data = [all_data[i] for i in range(len(all_data)) if i in test_indexes]

    return test_data, train_data
