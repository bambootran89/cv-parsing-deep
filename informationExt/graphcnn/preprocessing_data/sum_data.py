# -*- coding: utf-8 -*-
__author__ = 'Bamboo'
import glob
import numpy as np
import unicodedata
from sklearn.model_selection import train_test_split

import argparse

parser = argparse.ArgumentParser()
from graphcnn.utility.md_config import MdConfig

import json, re

config = MdConfig({
    'json_path': '../../labeled/english',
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
config = get_config()
print(config)  # print all the arguments


def get_textline_plus(a_l, pass_result={}, offset=0, count=0, drop_threshold=4, max_y_page=850, name=None):
    off = 0
    key_value_classes = []
    tag_classes = []
    result = {}

    def per_page(a_l):
        nonlocal count, result, off
        check = True
        for i in a_l:
            if type(i) == list:
                check = False
        if len(a_l) > 1 and type(a_l) == list and check:
            value = re.sub(" +", " ", a_l[1].strip())
            value = unicodedata.normalize("NFD", value)

            if len(value) < drop_threshold:
                return

            # normalizing text
            if len(value[1::2].strip()) == 0:
                value = value[0::2]

            x1, y1, x2, y2 = [int(float(n)) for n in a_l[0].split(",")]
            loc = [max_y_page - y2 + offset, x1, max_y_page - y1 + offset, x2]

            off = max([(max_y_page - y2), off])
            if len(a_l) <= 2:
                label = 'None'
                tag = 'None'
            else:
                if "tag" in a_l[2]:
                    tag = a_l[2]
                    try:
                        label = a_l[3]
                    except:
                        label = 'None'
                else:
                    label = a_l[2]
                    try:
                        tag = a_l[3]
                    except:
                        tag = 'None'
            if 'tag_ignore' in tag.strip():
                tag = 'None'

            key_value_classes.append(label)
            tag_classes.append(tag)

            result["text_line%d" % count] = {"value": value, "location": loc, "label": label, 'tag': tag}
            count += 1

        for a in a_l:
            if len(a) > 1 and type(a[1]) == list:
                per_page(a[1])

    per_page(a_l)

    pass_result.update(result)
    return pass_result, off, count, key_value_classes, tag_classes


def get_textline(a_l, pass_result={}, offset=0, count=0, drop_threshold=4, max_y_page=850, name=None):
    off = 0
    key_value_classes = []
    tag_classes = []
    result = {}

    def per_page(a_l):
        nonlocal count, result, off
        for a in a_l:

            if len(a) > 1 and type(a[1]) == list:
                per_page(a[1])
            else:

                value = re.sub(" +", " ", a[1].strip())
                value = unicodedata.normalize("NFD", value)

                if len(value) < drop_threshold:
                    continue

                # normalizing text
                if len(value[1::2].strip()) == 0:
                    value = value[0::2]

                x1, y1, x2, y2 = [int(float(n)) for n in a[0].split(",")]
                loc = [max_y_page - y2 + offset, x1, max_y_page - y1 + offset, x2]

                off = max([(max_y_page - y2), off])
                if len(a) <= 2:
                    label = 'None'
                    tag = 'None'
                else:
                    if "tag" in a[2]:
                        tag = a[2]
                        try:
                            label = a[3]
                        except:
                            label = 'None'
                    else:
                        label = a[2]
                        try:
                            tag = a[3]
                        except:
                            tag = 'None'
                if 'tag_ignore' in tag.strip():
                    tag = 'None'

                key_value_classes.append(label)
                tag_classes.append(tag)

                result["text_line%d" % count] = {"value": value, "location": loc, "label": label, 'tag': tag}
                count += 1

    per_page(a_l)

    pass_result.update(result)
    return pass_result, off, count, key_value_classes, tag_classes


def create_standard_data(json_dir):
    l_result = []
    key_value_classes = []
    tag_classes = []
    fs = glob.glob(json_dir + "/*json")
    for f in fs:
        with open(f) as data_file:
            try:
                data = json.load(data_file)
            except:
                print(f)
                continue
            offset = 0
            count = 0
            result = {}
            is_accept = True
            for p in data:
                p_result = get_textline(data[p], result, offset, count, name=f)
                if len(p_result[0]) == 0:
                    p_result = get_textline_plus(data[p], result, offset, count, name=f)

                result, offset, count, kv_classes, t_classes = p_result
                key_value_classes += kv_classes
                tag_classes += t_classes

            if is_accept:
                result['name'] = f.split("/")[-1]
                l_result.append(result)

    return l_result, sorted(list(set(key_value_classes))), sorted(list(set(tag_classes)))


if __name__ == '__main__':
    """
    it is main function
    """

    json_folder = config.json_path
    root = config.root_path

    dataset, key_value_classes, tag_classes = create_standard_data(json_folder)

    k_v_accepted = set(['key_value_name', 'key_value_dob', 'key_value_address',
                    'key_tel', 'key_email', 'value_name', 'key_address',
                    'value_email', 'value_tel', 'value_address', 'value_dob',
                    'key_name', 'key_dob', 'key_value_tel',
                    'key_value_email', 'key_skill', 'value_skill', 'key_edu'])

    tag_accepted = set(['tag_edu','tag_exp','tag_info','tag_skill'])



    # more embedding
    # more embedding
    can_be_removed = {'value_skill', 'value_soft', 'value_lang', 'value_exp-detail'}

    can_not_be_swapped = {'value_sum', 'value_exp-year', 'value_exp-title', 'value_edu-major',
                          'value_achievement', 'value_exp-detail', 'value_edu-shool', 'value_career-objective'}

    block_can_be_removed = {'career-objective', "_sum", "_lang", "_achievement", "_reference", "_strenght",
                            "_publication", "_soft-skill", "_bod", "_gpa", "_sex", 'expected-salary'}
    block_can_be_removed = {"None", "tag_certificate", "tag_honor_award",
                            "tag_lang", "tag_objective", "tag_publication", "tag_summary"}


    def generate_more_data(org_data, i=0, is_delete=False, is_fake_location=False, is_block_delete=False):
        import copy
        import random
        adding_data_train = []
        for item in org_data:
            case = copy.deepcopy(item)
            if (not is_delete) and (not is_fake_location) and (not is_block_delete):
                pass
            else:
                case['name'] = case['name'] + "_%d_fake" % i
            keys = list(case.keys())
            for key in keys:
                if key == 'name' or 'line' not in key:
                    continue
                if is_delete and (case[key].get('label') is None or case[key].get('label') in can_be_removed):
                    rate = np.random.random()
                    if rate < 0.15:
                        del case[key]
                    continue

                if is_fake_location:
                    x1, y1, x2, y2 = case[key]['location']
                    length = x2 - x1
                    high = y2 - y1
                    x1 += int(0.01 * np.random.rand() * length * (-1.0 if np.random.rand() < 0.5 else 1.0))
                    x2 += int(0.01 * np.random.rand() * length * (-1.0 if np.random.rand() < 0.5 else 1.0))
                    y1 += int(0.2 * np.random.rand() * high * (-1.0 if np.random.rand() < 0.5 else 1.0))
                    y2 += int(0.2 * np.random.rand() * high * (-1.0 if np.random.rand() < 0.5 else 1.0))

            if is_block_delete:
                keys = list(case.keys())
                for block in block_can_be_removed:
                    rate = np.random.random()
                    if rate > 0.15:
                        continue
                    for key in keys:
                        if key == 'name' or 'line' not in key:
                            continue
                        if block in case[key].get('tag'):
                            del case[key]
                            keys = list(case.keys())

            # relabeling key value
            keys = list(case.keys())
            for key in keys:
                if key == 'name' or 'line' not in key:
                    continue
                if case[key]['label'] not in k_v_accepted:
                    case[key]['label'] = 'None'


            # relabeling tag
            keys = list(case.keys())
            for key in keys:
                if key == 'name' or 'line' not in key:
                    continue
                if case[key]['tag'] not in tag_accepted:
                    case[key]['tag'] = 'None'

            adding_data_train.append(case)
        return adding_data_train


    dataset = generate_more_data(dataset)
    unique_files = []

    dict_label_value = {}
    dict_label_tag = {}
    for case in dataset:
        name = case['name'].split("/")[-1]
        unique_files.append(name)
        for key in case:
            if key == 'name' or 'line' not in key:
                continue
            l = case[key]['label']
            if l != 'None':
                dict_label_value[l] = dict_label_value.get(l, []) + [case[key]['value']]

            l = case[key]['tag']
            if l != 'None':
                dict_label_tag[l] = dict_label_tag.get(l, []) + [case[key]['tag']]

    print(dict_label_value.keys())
    print(dict_label_tag.keys())

    unique_files = list(set(unique_files))

    unique_train, unique_test, _, _ = train_test_split(unique_files,
                                                       range(len(unique_files)),
                                                       test_size=0.3,
                                                       random_state=4200,
                                                       shuffle=True)
    data_train = []
    data_test = []
    # data_validation = []

    for case in dataset:
        name = case['name'].split("/")[-1]
        if name in unique_train:
            data_train.append(case)
        else:  # name in unique_test:
            data_test.append(case)
        # else:
        #    data_validation.append(case)

    adding_data_train = generate_more_data(data_train, i=2, is_delete=True, is_fake_location=True) + \
                        generate_more_data(data_train, i=4, is_block_delete=True, is_fake_location=True) + \
                        generate_more_data(data_train, i=5, is_block_delete=True) + \
                        generate_more_data(data_train, i=6, is_block_delete=True, is_delete=True,
                                           is_fake_location=True) +\
                        generate_more_data(data_train, i=7, is_delete=True, is_fake_location=True) + \
                        generate_more_data(data_train, i=8, is_block_delete=True, is_fake_location=True) + \
                        generate_more_data(data_train, i=10, is_block_delete=True) + \
                        generate_more_data(data_train, i=11, is_block_delete=True, is_delete=True,
                                           is_fake_location=True)

    data_train = data_train + adding_data_train

    accepted_classes = ["None"] + sorted(k_v_accepted)
    tag_classes = ['None'] + sorted(tag_accepted)

    adding_data_test = generate_more_data(data_test, i=3, is_delete=True, is_fake_location=True) + \
                        generate_more_data(data_test, i=4, is_block_delete=True, is_fake_location=True) + \
                        generate_more_data(data_test, i=5, is_block_delete=True) + \
                        generate_more_data(data_test, i=6, is_block_delete=True, is_delete=True,
                                           is_fake_location=True) +\
                        generate_more_data(data_test, i=7, is_delete=True, is_fake_location=True) + \
                        generate_more_data(data_test, i=8, is_block_delete=True, is_fake_location=True) + \
                        generate_more_data(data_test, i=10, is_block_delete=True) + \
                        generate_more_data(data_test, i=11, is_block_delete=True, is_delete=True,
                                           is_fake_location=True)

    data_test= data_test + adding_data_test

    print("data_train: ", len(data_train))
    print("data_test: ", len(data_test))

    classes = {"classes": accepted_classes, "tags": tag_classes}
    import json

    with open(root + 'data/dataset_train_sum.json', 'w') as outfile:
        json.dump(data_train, outfile, default=int)
    with open(root + 'data/dataset_test_sum.json', 'w') as outfile:
        json.dump(data_test, outfile, default=int)
    with open(root + 'data/classes_sum.json', 'w') as outfile:
        json.dump(classes, outfile, default=str)

    print(dict_label_value.keys())

    print("classes = ", classes)
