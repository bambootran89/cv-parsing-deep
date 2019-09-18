__author__ = 'bamboo'
from functools import cmp_to_key
from sklearn.metrics.pairwise import manhattan_distances
import numpy as np


def __cmp_func(a, b):
    x_a, y_a = a[1], a[0]
    x_b, y_b = b[1], b[0]
    x_jitter = 10
    y_jitter = 10
    if abs(x_a - x_b) < x_jitter:
        x_a = x_b

    if abs(y_a - y_b) < y_jitter:
        y_a = y_b

    a, b = (y_a, x_a), (y_b, x_b)
    if a < b:
        return -1
    elif a > b:
        return 1
    else:
        return 0


def get_limit_box(cv):
    settings = {'tag_info': 0.6,
                'tag_skill': 0.6,
                'tag_exp': 0.9,
                'tag_edu': 0.6}

    boxes = dict()
    set_of_lines = set()

    for tag in cv:
        loc = tag['rect']
        sorted_index = sorted(range(len(loc)), key=lambda k: cmp_to_key(__cmp_func)(loc[k]))
        conf = tag['graphcnn_confidence']
        indexes = range(len(sorted_index))
        act_index_boxes = []
        for i in indexes:
            l_i = sorted_index[i]
            if conf[l_i] < settings[tag['name']] and tag['line'][l_i] in set_of_lines:
                continue
            if tag['name'] == 'tag_info' and loc[i][0] > 1000:
                continue

            if i == 0:
                forward = 499
                try:
                    backward = manhattan_distances([loc[l_i][:2]], [loc[i + 1][:2]])[0][0]
                except:
                    backward = 0.0
            elif 0 < i < len(indexes) - 1:
                forward = manhattan_distances([loc[l_i][:2]], [loc[i - 1][:2]])[0][0]
                backward = manhattan_distances([loc[l_i][:2]], [loc[i + 1][:2]])[0][0]
            else:
                forward = manhattan_distances([loc[l_i][:2]], [loc[i - 1][:2]])[0][0]
                backward = 499

            if (forward <= 200 or backward <= 200) and (forward < 500 and backward < 500):
                act_index_boxes.append(loc[l_i])
            set_of_lines.add(tag['line'][l_i])

        if tag['name'] == 'tag_exp':
            x_mean = np.mean([i[1] for i in act_index_boxes])
            act_index_boxes = [i for i in act_index_boxes if abs(i[1] - x_mean) * 1.0 / x_mean < 0.3]

        if tag['name'] != 'tag_exp':
            y_mean = np.mean([i[0] for i in act_index_boxes])
            act_index_boxes = [i for i in act_index_boxes if abs(i[0] - y_mean) * 1.0 / y_mean < 0.5]

        if len(act_index_boxes) > 0:
            y_max = max(act_index_boxes, key=lambda x: x[-2])[-2]
            x_max = max(act_index_boxes, key=lambda x: x[-1])[-1]
            y_min = min(act_index_boxes, key=lambda x: x[0])[0]
            x_min = min(act_index_boxes, key=lambda x: x[1])[1]
            boxes[tag['name']] = (y_min, x_min, y_max, x_max)

    return boxes


def is_in_box(loc, box, offset=0):
    if (max(0, box[0] - offset) <= loc[0] <= box[-2] + offset) \
            and (max(0, box[1] - offset) <= loc[1] <= box[-1] + offset):
        return True
    else:
        return False


def rules(json_input, predicted):
    cv = []
    for tag in ['tag_info', 'tag_edu', 'tag_skill', 'tag_exp']:
        for p in predicted:
            if p['name'] == tag:
                cv.append(p)
                break

    values = []
    rects = []
    graphcnn_confidences = []
    lines = []

    for t_line in json_input:
        if type(json_input[t_line]) is str:
            continue
        values += [json_input[t_line]['value']]
        rects += [json_input[t_line]['location']]
        graphcnn_confidences += [0.99]
        lines += [t_line]

    boxes = get_limit_box(cv)
    result = {}
    ls = []
    for tag in boxes:
        rs = []
        vs = []
        cons = []
        offset = 20
        ls_inside = []
        if tag == 'tag_info':
            for item in cv:
                if item['name'] == tag:
                    for i in range(len(item['rect'])):
                        if item['rect'][i][0] < 1000:
                            rs += [item['rect'][i]]
                            vs += [item['value'][i]]
                            cons += [item['graphcnn_confidence'][i]]
                            ls += [item['line'][i]]
                            ls_inside += [item['line'][i]]

        for i in range(len(values)):
            if is_in_box(rects[i], boxes[tag], offset=offset)\
                    and (lines[i] not in set(ls_inside))\
                    and not (lines[i] in set(ls) and tag == 'tag_exp'):
                vs.append(values[i])
                rs.append(rects[i])
                ls.append(lines[i])
                ls_inside.append(lines[i])
                cons.append(graphcnn_confidences[i])

        sorted_index = sorted(range(len(rs)), key=lambda k: cmp_to_key(__cmp_func)(rs[k]))
        result[tag] = []
        for i in sorted_index:
            result[tag].append([vs[i],rs[i],cons[i]])

    return result