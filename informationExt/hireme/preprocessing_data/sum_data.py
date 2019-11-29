# -*- coding: utf-8 -*-
__author__ = 'Bamboo'
import numpy as np
import argparse

parser = argparse.ArgumentParser()
from hireme.preprocessing_data.textline_converter import *


def gendata(config, aboxes=None):
    json_folder = config.get_path('json_path')
    dataset_train, _ = create_standard_data("%s/train" % json_folder, aboxes)
    dataset_test, _ = create_standard_data("%s/test" % json_folder, aboxes)

    dict_label_tag = {}
    unique_files = []
    dataset = dataset_train + dataset_test
    for case in dataset:
        name = case['name'].split("/")[-1]
        unique_files.append(name)
        for key in case:
            if key == 'name' or 'line' not in key:
                continue

            l = case[key]['tag']
            if l != 'None':
                dict_label_tag[l] = dict_label_tag.get(l, []) + [case[key]['tag']]

    print(dict_label_tag.keys())

    tag_accepted = {'tag_edu', 'tag_exp', 'tag_info', 'tag_skill'}

    # more embedding
    # more embedding
    can_be_removed = {'tag_info',
                    'tag_exp',
                    'tag_edu',
                    'tag_skill',
                    'tag_summary',
                    'tag_edu',
                    'tag_objective',
                    'tag_honor_award',
                    'tag_lang',
                    'tag_publication',
                    'tag_exp',
                    'tag_edu',
                    }

    block_can_be_removed = {"None", "tag_certificate", "tag_honor_award",
                            "tag_lang", "tag_objective", "tag_publication", "tag_summary"}

    def generate_more_data(org_data, i=0, is_delete=False, is_fake_location=False, is_block_delete=False, move_to=None):
        import copy
        add_d_train = []
        for item in org_data:
            is_fake = False
            case = copy.deepcopy(item)
            if (not is_delete) and (not is_fake_location) and (not is_block_delete):
                pass
            else:
                case['name'] = case['name'] + "_%d_fake" % i
            keys = list(case.keys())
            change_count = 0
            for key in keys:
                if key == 'name' or 'line' not in key:
                    continue
                if is_delete and (case[key].get('tag') is None or case[key].get('tag') in can_be_removed):
                    rate = np.random.random()
                    if rate < 0.2:
                        is_fake = True
                        change_count += 1
                        del case[key]
                    continue

                if is_fake_location:
                    x1, y1, x2, y2 = case[key]['location']
                    length = x2 - x1
                    high = y2 - y1
                    x1 += int(0.02 * np.random.rand() * length * (-1.0 if np.random.rand() < 0.5 else 1.0))
                    x2 += int(0.02 * np.random.rand() * length * (-1.0 if np.random.rand() < 0.5 else 1.0))
                    y1 += int(0.25 * np.random.rand() * high * (-1.0 if np.random.rand() < 0.5 else 1.0))
                    y2 += int(0.25 * np.random.rand() * high * (-1.0 if np.random.rand() < 0.5 else 1.0))
                    if np.random.random() < (1.0 / len(keys) * 0.6):
                        is_fake = True

            if is_block_delete:
                keys = list(case.keys())
                for block in block_can_be_removed:
                    rate = np.random.random()
                    if rate > 0.1:
                        continue
                    for key in keys:
                        if key == 'name' or 'line' not in key:
                            continue
                        if block in case[key].get('tag'):
                            is_fake = True
                            del case[key]
                            change_count += 1
                            keys = list(case.keys())

            # relabeling key value
            keys = list(case.keys())
            for key in keys:
                if key == 'name' or 'line' not in key:
                    continue

            # relabeling tag
            keys = list(case.keys())
            for key in keys:
                if key == 'name' or 'line' not in key:
                    continue
                if case[key]['tag'] not in tag_accepted:
                    case[key]['tag'] = 'None'
            if len(case) < 35:
                print(case['name'])
            else:
                if not (is_delete or is_fake_location or is_block_delete):
                    add_d_train.append(case)
                if is_fake:
                    if change_count == 0:
                        add_d_train.append(case)
                    else:
                        if 1.0 * change_count / len(keys) >= 0.1:
                            if isinstance(move_to, list) and 1.0 * change_count / len(keys) >= 0.5:
                                move_to.append(case)
                            else:
                                add_d_train.append(case)
                            print("change: ", change_count, len(keys), is_fake)
        return add_d_train

    dataset_train = generate_more_data(dataset_train)
    dataset_test = generate_more_data(dataset_test)

    move_to = []
    adding_data_train = generate_more_data(dataset_train, i=2, is_delete=True, is_fake_location=True, move_to=move_to) + \
                        generate_more_data(dataset_train, i=4, is_block_delete=True, is_fake_location=True,
                                           move_to=move_to) + \
                        generate_more_data(dataset_train, i=5, is_block_delete=True, move_to=move_to) + \
                        generate_more_data(dataset_train, i=6, is_block_delete=True, is_delete=True,
                                           is_fake_location=True, move_to=move_to) + \
                        generate_more_data(dataset_train, i=7, is_delete=True, is_fake_location=True, move_to=move_to) + \
                        generate_more_data(dataset_train, i=8, is_block_delete=True, is_fake_location=True,
                                           move_to=move_to) + \
                        generate_more_data(dataset_train, i=10, is_block_delete=True, move_to=move_to) + \
                        generate_more_data(dataset_train, i=11, is_block_delete=True, is_delete=True,
                                           is_fake_location=True, move_to=move_to) + \
                        generate_more_data(dataset_train, i=12, is_block_delete=True, is_delete=True,
                                           is_fake_location=True, move_to=move_to) + \
                        generate_more_data(dataset_train, i=13, is_block_delete=True, is_delete=True,
                                           is_fake_location=True, move_to=move_to) + \
                        generate_more_data(dataset_train, i=14, is_block_delete=True, is_delete=True,
                                           is_fake_location=True, move_to=move_to) + \
                        generate_more_data(dataset_train, i=15, is_block_delete=True, is_delete=True,
                                           is_fake_location=True, move_to=move_to) + \
                        generate_more_data(dataset_train, i=16, is_block_delete=True, is_delete=True,
                                           is_fake_location=True, move_to=move_to)

    dataset_train = dataset_train + adding_data_train

    tag_classes = ['None'] + sorted(tag_accepted)

    adding_data_test = generate_more_data(dataset_test, i=3, is_delete=True, is_fake_location=True) + \
                       generate_more_data(dataset_test, i=4, is_block_delete=True, is_fake_location=True) + \
                       generate_more_data(dataset_test, i=5, is_block_delete=True) + \
                       generate_more_data(dataset_test, i=6, is_block_delete=True, is_delete=True,
                                          is_fake_location=True) + \
                       generate_more_data(dataset_test, i=7, is_delete=True, is_fake_location=True) + \
                       generate_more_data(dataset_test, i=8, is_block_delete=True, is_fake_location=True) + \
                       generate_more_data(dataset_test, i=10, is_block_delete=True) + \
                       generate_more_data(dataset_test, i=11, is_block_delete=True, is_delete=True,
                                          is_fake_location=True) + \
                       generate_more_data(dataset_test, i=12, is_block_delete=True, is_delete=True,
                                          is_fake_location=True) + \
                       generate_more_data(dataset_test, i=13, is_block_delete=True, is_delete=True,
                                          is_fake_location=True) + \
                       generate_more_data(dataset_test, i=14, is_block_delete=True, is_delete=True,
                                          is_fake_location=True) + \
                       generate_more_data(dataset_test, i=15, is_block_delete=True, is_delete=True,
                                          is_fake_location=True) + \
                       generate_more_data(dataset_test, i=16, is_block_delete=True, is_delete=True,
                                          is_fake_location=True)

    dataset_test = dataset_test + adding_data_test + move_to
    classes = { "info": tag_classes}

    return dataset_train, dataset_test, classes, move_to
