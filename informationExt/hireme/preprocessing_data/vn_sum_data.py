# -*- coding: utf-8 -*-
__author__ = 'Bamboo'
import argparse

parser = argparse.ArgumentParser()
from hireme.utility.md_config import MdConfig
from hireme.preprocessing_data.sum_data import gendata


if __name__ == '__main__':
    """
    it is main function
    """
    config = MdConfig({
        'json_path': '../../labeled/vietnamese',
        'root_path': './'
    })

    print(config)

    dataset_train_labeled, dataset_test_labeled, classes, move_to_labeled = gendata(config)

    config = MdConfig({
        'json_path': '../../new_cvs/vietnamese',
        'root_path': './'
    })
    print(config)

    dataset_train_new, dataset_test_new, _, move_to_new = gendata(config)

    config = MdConfig({
        'json_path': '../../cvs_need_check/vietnamese',
        'root_path': './'
    })
    print(config)

    dataset_train_need, dataset_test_need, _, move_to_need = gendata(config)

    dataset_train = dataset_train_labeled + dataset_train_new + dataset_train_need
    dataset_test = dataset_test_labeled + dataset_test_new + dataset_test_need
    move_to = move_to_labeled + move_to_new + move_to_need

    print("data_train: ", len(dataset_train))
    print("data_test: ", len(dataset_test))
    print("move_to: ", len(move_to))

    import json
    root = config.get_path('root_path')
    with open(root + 'data/vn_dataset_train_sum.json', 'w') as outfile:
        json.dump(dataset_train, outfile, default=int)
    with open(root + 'data/vn_dataset_test_sum.json', 'w') as outfile:
        json.dump(dataset_test, outfile, default=int)
    with open(root + 'data/vn_classes_sum.json', 'w') as outfile:
        json.dump(classes, outfile, default=str)

    print("classes = ", classes)