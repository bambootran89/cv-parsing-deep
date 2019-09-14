# -*- coding: utf-8 -*-
__author__ = 'Bamboo'
import unicodedata
import json, re
import glob


def get_textline(a_l, pass_result={}, offset=0, count=0, drop_threshold=2, max_y_page=850, name=None):
    off = 0
    key_value_classes = []
    tag_classes = []
    result = {}

    def per_page(a_l_inside):
        nonlocal count, result, off

        check = False
        if isinstance(a_l_inside, list):
            check = True
            for i in a_l_inside:
                if isinstance(i, list):
                    check = False
                    break
        if check:
            a_l_inside = [a_l_inside]

        if isinstance(a_l_inside, str):
            return

        for a in a_l_inside:
            if isinstance(a, str):
                continue
            elif len(a) > 1 and type(a[1]) == list:
                per_page(a)
            elif isinstance(a, list) and len(a)==1 and isinstance(a[0], list):
                per_page(a[0])
            else:
                value = re.sub(" +", " ", a[1].strip())
                try:
                    check_loc = value.split(",")
                    check_loc = [float(i) for i in check_loc]
                    if len(check_loc)==4:
                        continue
                except:
                    pass
                value = unicodedata.normalize("NFD", value)

                if len(value) < drop_threshold:
                    continue

                # normalizing text
                if len(value[1::2].strip()) == 0:
                    value = value[0::2]

                x1, y1, x2, y2 = [int(float(n)) for n in a[0].split(",")]
                loc = [max_y_page - y2 + offset, x1, max_y_page - y1 + offset, x2]

                off = max([(max_y_page - y2 + offset), off])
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
            if 'page_0' not in data:
                if 'tag_ignore' in data:
                    data['page_0'] = data['tag_ignore']
                    del data['tag_ignore']
                if 'page_ignore' in data:
                    data['page_0'] = data['page_ignore']
                    del data['page_ignore']

            for p in sorted(data.keys()):
                p_result = get_textline(data[p], result, offset, count, name=f)
                result, offset, count, kv_classes, t_classes = p_result
                key_value_classes += kv_classes
                tag_classes += t_classes

            if is_accept:
                result['name'] = f.split("/")[-1]
                l_result.append(result)

    return l_result, sorted(list(set(key_value_classes))), sorted(list(set(tag_classes)))


