from hireme.preprocessing_data.ner_data import read_raw_data
import numpy as np
import re


def create_data(params):
    ner_limit = set([re.sub("B-|I-|O","", s) for s in params['id_to_iob'].values() if len(re.sub("B-|I-|O","", s))>0])
    all_data = read_raw_data(params['data_file'], params['sequence_lengths'], ner_limit= ner_limit)
    np.random.seed(params['random_seed'])
    test_indexes = set(np.random.choice(len(all_data), int(params['test_rate'] * len(all_data)), replace=False))

    train_indexes = set(range(len(all_data))) - set(test_indexes)
    train_data = [all_data[i] for i in range(len(all_data)) if i in train_indexes]
    test_data = [all_data[i] for i in range(len(all_data)) if i in test_indexes]

    return test_data, train_data