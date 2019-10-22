# -*- coding: utf-8 -*-
__author__ = 'Bamboo'
import unicodedata
import json, re
import glob
from pdfrw import PdfReader
from hireme.preprocessing_data.convert_boxes_textline import find_boxes, get_tag

normal_x = 650
normal_y = 850
OFFSET_SIZE = 17


def get_textline(a_l, page_size, pass_result={}, offset=0, count=0, drop_threshold=2, boxes =[], name=None):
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
            if isinstance(a, str) or len(a)==0:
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

                x1, y1, x2, y2 = [float(n) for n in a[0].split(",")]
                if y1 == y2:
                    y2 += OFFSET_SIZE
                img_tag = get_tag((x1, y1, x2, y2), boxes)

                if page_size:
                    x_ratio = 1.0*float(page_size[-2])/normal_x
                    y_ratio = 1.0*float(page_size[-1])/normal_y
                    #print("from: ", x1, y1, x2, y2)
                    x1, x2 = int(x1/x_ratio), int(x2/x_ratio)
                    y1, y2 = int(y1/y_ratio) ,int(y2/y_ratio)

                #print("to: ", x1, y1, x2, y2)
                loc = [normal_y - y2 + offset, x1, normal_y - y1 + offset, x2]

                off = max([(normal_y - y2 + offset), off])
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

                if img_tag is not None:
                    tag = img_tag

                key_value_classes.append(label)
                tag_classes.append(tag)

                result["text_line%d" % count] = {"value": value, "location": loc, "label": label, 'tag': tag}
                count += 1

    per_page(a_l)

    pass_result.update(result)
    return pass_result, off, count, key_value_classes, tag_classes


def create_standard_data(source_dir):
    l_result = []
    key_value_classes = []
    tag_classes = []
    json_fs = glob.glob(source_dir + "/*json")
    for f in json_fs:
        with open(f) as data_file:
            try:
                data = json.load(data_file)
                pdf = PdfReader(re.sub("json", "pdf", f))
            except:
                print(f)
                continue

            page_size = {}
            for i in range(len(pdf.pages)):
                page_size["page_%d" % i] = pdf.pages[i].MediaBox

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
                boxes = find_boxes(re.sub(".json", "%s.xml" % p, f))
                p_result = get_textline(data[p], page_size[p], result, offset, count, boxes=boxes, name=f)
                result, offset, count, kv_classes, t_classes = p_result
                key_value_classes += kv_classes
                tag_classes += t_classes

            if is_accept:
                result['name'] = f.split("/")[-1]
                l_result.append(result)

    return l_result, sorted(list(set(key_value_classes))), sorted(list(set(tag_classes)))