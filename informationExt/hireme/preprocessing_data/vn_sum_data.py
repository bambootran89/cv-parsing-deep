# -*- coding: utf-8 -*-
__author__ = 'Bamboo'
import argparse

parser = argparse.ArgumentParser()
from hireme.utility.md_config import MdConfig
from hireme.preprocessing_data.sum_data import gendata

config = MdConfig({
    'json_path': '../../labeled/vietnamese',
    'root_path': './'
})


def get_config():
    config, unparsed = parser.parse_known_args()
    return config


data_arg = parser.add_argument_group('Data')
data_arg.add_argument('--json_path', type=str, default=config.get_path('json_path'),
                      help="json label dataset directory")
data_arg.add_argument('--root_path', type=str, default=config.get_path('root_path'),
                      help="json label dataset directory")


if __name__ == '__main__':
    """
    it is main function
    """
    config = get_config()
    dataset_train, dataset_test, classes, move_to = gendata(config)

    print("data_train: ", len(dataset_train))
    print("data_test: ", len(dataset_test))
    print("move_to: ", len(move_to))

    import json
    root = config.root_path
    with open(root + 'data/vn_dataset_train_sum.json', 'w') as outfile:
        json.dump(dataset_train, outfile, default=int)
    with open(root + 'data/vn_dataset_test_sum.json', 'w') as outfile:
        json.dump(dataset_test, outfile, default=int)
    with open(root + 'data/vn_classes_sum.json', 'w') as outfile:
        json.dump(classes, outfile, default=str)

    print("classes = ", classes)