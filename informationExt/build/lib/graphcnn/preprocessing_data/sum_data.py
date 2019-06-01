# -*- coding: utf-8 -*-
__author__ = 'Bamboo'
import glob
import numpy as np
import re, json
from graphcnn.model.tokenization import Tokenizer
from sklearn.model_selection import train_test_split

import argparse
parser = argparse.ArgumentParser()
from graphcnn.utility.md_config import MdConfig


config = MdConfig({
    'json_path':'../../labeled',
    'root_path':'./'
})
# get arguments
def get_config():
    config, unparsed = parser.parse_known_args()
    return config

data_arg = parser.add_argument_group('Data')
data_arg.add_argument('--json_path', type=str, default=config.get_path('json_path'), help="json label dataset directory")
data_arg.add_argument('--root_path', type=str, default=config.get_path('root_path'), help="json label dataset directory")
config = get_config()
print(config)           # print all the arguments


def get_textline(a_l, result={}, offset=0, count=0, drop_threshold=3, max_y_page=850):
    off = 0
    accepted_classes = []
    def per_page(a_l):
        nonlocal count, result, off
        for a in a_l:
            if len(a) > 1 and type(a[1]) == list:
                per_page(a[1])
            else:
                value = re.sub(" +", " ", a[1].strip())

                if len(value) < drop_threshold:
                    continue

                # normalizing text
                if len(value[1::2].strip()) == 0:
                    value = value[0::2]

                x1, y1, x2, y2 = [int(float(n)) for n in a[0].split(",")]
                loc = [max_y_page - y2 + offset, x1, max_y_page - y1 + offset, x2]

                off = max([(max_y_page - y2), off])

                try:
                    label = a[2]
                    accepted_classes.append(label)
                except:
                    label = "None"
                result["text_line%d" % count] = {"value": value, "location": loc, "label": label}

                count += 1
    per_page(a_l)
    return result, off, count,accepted_classes


def create_standard_data(json_dir):
    l_result = []
    accepted_classes = []

    for f in glob.glob(json_dir+"/*json"):
        with open(f) as data_file:
            try:
                data = json.load(data_file)
            except:
                print(f)
                continue
            offset = 0
            count = 0
            result = {}
            for p in data:
                result, offset, count, acc_classes = get_textline(data[p], result, offset, count)
                accepted_classes+=acc_classes
            result['name'] = f.split("/")[-1]

            l_result.append(result)

    return l_result, sorted(list(set(accepted_classes)))


if __name__ == '__main__':
    """
    it is main function
    """

    json_folder = config.json_path
    root = config.root_path

    dataset, _ = create_standard_data(json_folder)

    unique_files = []

    dict_label_value = {}
    for case in dataset:
        name = case['name'].split("/")[-1]
        unique_files.append(name)
        for key in case:
            if key== 'name' or 'line' not in key:
                continue
            l = case[key]['label']
            if l!='None':
                dict_label_value[l] = dict_label_value.get(l,[])+[case[key]['value']]

    accepted = set(['key_value_name', 'key_value_dob', 'key_value_address',
     'key_tel', 'key_email','value_name', 'key_acadamic-degree', 'key_address', 'value_email', 'value_tel',
     'value_address', 'value_dob', 'key_name', 'key_dob', 'value_acadamic-degree', 'key_value_tel', 'key_value_email'])

    dict_label_value = {key:len(dict_label_value[key]) for key in dict_label_value
                        if ((not (len(dict_label_value[key])<5
                            and sum(["value" in key, "key" in key])<2))
                           or
                           ("key" in key and "value" not in key))
                           and key in accepted
                        }

    #reset dataset
    for case in dataset:
        name = case['name'].split("/")[-1]
        for key in case:
            if key== 'name' or 'line' not in key:
                continue
            l = case[key]['label']
            if l not in dict_label_value:
                case[key]['label'] = 'None'

    unique_files = list(set(unique_files))
    
    unique_train, unique_test,_,_ = train_test_split(unique_files, range(len(unique_files)), test_size=0.2, random_state=4200,shuffle=True)
    unique_train, unique_val,_,_  = train_test_split(unique_train, range(len(unique_train)), test_size=0.15, random_state=4200,shuffle=True)

    data_train = []
    data_test  = []
    data_validation = []

    for case in dataset:
        name = case['name'].split("/")[-1]
        if name in unique_train:
            data_train.append(case)
        elif name in unique_test:
            data_test.append(case)
        else:
            data_validation.append(case)
        
    print("data_train: ", len(data_train))
    print("data_test: ", len(data_test))
    print("data_validation: ", len(data_validation))

    swap_dict_label_value = {}
    for case in data_train:
        for key in case:
            if key== 'name' or 'line' not in key:
                continue
            l = case[key]['label']
            if l!='None':
                swap_dict_label_value[l] = swap_dict_label_value.get(l,[])+[case[key]['value']]
    #more data
    #more data
    can_be_removed = {'value_skill', 'value_soft', 'value_lang', 'value_exp-detail'}

    can_not_be_swapped = {'value_sum', 'value_exp-year', 'value_exp-title', 'value_edu-major','value_achievement'
                          ,'value_exp-detail', 'value_edu-shool','value_career-objective'}
    block_can_be_removed = {'career-objective', "_sum", "_lang", "_achievement", "_reference", "_strenght",
                            "_publication", "_soft-skill", "_bod", "_gpa", "_sex",'expected-salary'}

    def generate_more_data(org_data, i=0, is_delete=False, is_fake_location=False, is_block_delete=False, is_swap=True):
        import copy
        import random

        adding_data_train = []
        for item in org_data:
            case = copy.deepcopy(item)
            case['name'] = case['name'] + "_%d_fake" % i
            keys = list(case.keys())
            for key in keys:
                if key == 'name' or 'line' not in key:
                    continue
                if case[key].get('label') is None or case[key].get('label') in can_be_removed:
                    if is_delete:
                       rate = np.random.random()
                       if rate < 0.15:
                           del case[key]
                    continue
                f_key = case[key]['label']

                if f_key != None and is_swap:
                    if swap_dict_label_value.get(f_key) is None \
                            or str(swap_dict_label_value.get(f_key)) in can_not_be_swapped:
                        pass
                    else:
                        case[key]['value'] = np.random.choice(swap_dict_label_value[f_key], 1)[0]


                if is_fake_location:
                    x1,y1,x2,y2 = case[key]['location']
                    length = x2-x1
                    high = y2-y1
                    x1 += int(0.01* np.random.rand() * length * (-1.0 if np.random.rand() < 0.5 else 1.0))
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
                        if block in case[key].get('label'):
                            del case[key]
                            keys = list(case.keys())

            adding_data_train.append(case)
        return adding_data_train


    adding_data_train = generate_more_data(data_train, i=7, is_delete=True, is_fake_location=True,is_swap=False) + \
                        generate_more_data(data_train, i=8, is_delete=True, is_fake_location=True,is_swap=False) + \
                        generate_more_data(data_train, i=9, is_block_delete=True, is_swap=False) + \
                        generate_more_data(data_train, i=10, is_block_delete=True, is_swap=False) + \
                        generate_more_data(data_train, i=11, is_block_delete=True, is_delete=True, is_fake_location=True,
                                           is_swap=False)

    data_train = data_train + adding_data_train
    accepted_classes = ["None"] + sorted(dict_label_value.keys())

    print("len(data_train)=",len(data_train))

    import json
    with open(root+'data/dataset_train_sum.json', 'w') as outfile:
        json.dump(data_train, outfile,default=int)
    with open(root+'data/dataset_val_sum.json', 'w') as outfile:
        json.dump(data_validation, outfile,default=int)
    with open(root+'data/dataset_test_sum.json', 'w') as outfile:
        json.dump(data_test, outfile,default=int)
    with open(root+'data/classes_sum.json', 'w') as outfile:
        json.dump(accepted_classes, outfile,default=str)
    
    values = []
    import re
    for case in data_train:
        for key in case:
            if key== 'name' or 'line' not in key:
                continue
            if case[key]['label'] == 'None' or case[key]['label']=="":
                continue
            text = re.sub("\s","",case[key]['value'])
            values+=(list(text))

    values = []
    for case in data_train:
        for key in case:
            if type(case.get(key)) is not dict:
                continue
            v = case[key].get('value',None)
            if v is None:
                continue
            if v is not None and v !="" and v!=" ":
                values.append(v)

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(values)

    from sklearn.externals import joblib
    joblib.dump(tokenizer, root+ "data/tfidf_tokenizer.joblib")

    print("accepted_classes = ", accepted_classes)
    print("dict_label_value",dict_label_value)
