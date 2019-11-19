# -*- coding: utf-8 -*-
__author__ = 'Bamboo'
import unicodedata
import json, re
import glob
from pdfrw import PdfReader
from hireme.preprocessing_data.convert_boxes_textline import find_boxes, get_tag
from hireme.preprocessing_data.cvat import create_all_boxes
normal_x = 650
normal_y = 850
OFFSET_SIZE = 17


def get_textline(a_l, page_size, pass_result={}, offset=0, count=0, drop_threshold=2, boxes =[], name=None):
    off = 0
    tag_classes = []
    result = {}

    def per_page(a_l_inside):
        nonlocal count, result, off
        for a in a_l_inside:
            value = re.sub(" +", " ", a[1].strip())
            value = unicodedata.normalize("NFD", value)

            # normalizing text
            if len(value[1::2].strip()) == 0:
                value = value[0::2]
            if len(value) < drop_threshold:
                continue

            x1, y1, x2, y2 = [float(n) for n in a[0].split(",")]
            if y1 == y2:
                y2 += OFFSET_SIZE
            img_tag = get_tag((x1, y1, x2, y2), boxes)

            if page_size:
                x_ratio = 1.0 * float(page_size[0]) / normal_x
                y_ratio = 1.0 * float(page_size[1]) / normal_y
                # print("from: ", x1, y1, x2, y2)
                x1, x2 = int(x1 / x_ratio), int(x2 / x_ratio)
                y1, y2 = int(y1 / y_ratio), int(y2 / y_ratio)

            # print("to: ", x1, y1, x2, y2)
            loc = [normal_y - y2 + offset, x1, normal_y - y1 + offset, x2]

            off = max([(normal_y - y2 + offset), off])

            if img_tag is not None:
                tag = img_tag
            else:
                tag = 'None'
            tag_classes.append(tag)

            result["text_line%d" % count] = {"value": value, "location": loc, 'tag': tag}
            count += 1

    per_page(a_l)

    pass_result.update(result)
    return pass_result, off, count, tag_classes


def create_standard_data(source_dir):
    l_result = []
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
                _, _, ptw, pth = pdf.pages[i].MediaBox
                page_size["page_%d" % i] = [ptw, pth]

            offset = 0
            count = 0
            result = {}
            is_accept = True

            for p in sorted(data.keys()):
                boxes = find_boxes(re.sub(".json", "%s.xml" % p, f))
                p_result = get_textline(data[p], page_size[p], result, offset, count, boxes=boxes, name=f)
                result, offset, count, t_classes = p_result
                tag_classes += t_classes

            if is_accept:
                result['name'] = f.split("/")[-1]
                l_result.append(result)

    return l_result, sorted(list(set(tag_classes)))


def create_standard_cvat(source_dir, cvat_f):
    l_result = []
    tag_classes = []
    json_fs = glob.glob(source_dir + "/*json")
    all_boxes = create_all_boxes(cvat_f, except_frame_id = [329,330])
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
                _, _, ptw, pth = pdf.pages[i].MediaBox
                page_size["page_%d" % i] = [ptw, pth]

            offset = 0
            count = 0
            result = {}
            is_accept = True

            for p in sorted(data.keys()):
                boxes = find_boxes(re.sub(".json", "%s.jpeg" % p, f))
                p_result = get_textline(data[p], page_size[p], result, offset, count, boxes=boxes, name=f)
                result, offset, count, t_classes = p_result
                tag_classes += t_classes

            if is_accept:
                result['name'] = f.split("/")[-1]
                l_result.append(result)

    return l_result, sorted(list(set(tag_classes)))