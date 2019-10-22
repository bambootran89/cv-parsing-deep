from typing import Dict

__author__ = 'bamboo'
from functools import cmp_to_key
from sklearn.metrics.pairwise import manhattan_distances
import numpy as np
import re
from gensim.parsing.preprocessing import strip_non_alphanum, strip_punctuation, \
    strip_multiple_whitespaces, split_alphanum, strip_tags

from hireme.keywords import *

settings = {'tag_info': 0.7,
            'tag_skill': 0.7,
            'tag_exp': 0.7,
            'tag_edu': 0.7}

ENALBE_RULE_THRESHOLD = dict(tag_info=5, tag_skill=5, tag_exp=0, tag_edu=5)


def preprocess(text, funcs=[strip_non_alphanum,
                            strip_multiple_whitespaces]):
    '''
    Clean the raw text
    :type text: object
    :param text: str: raw text
    :param funcs: list: list of  cleaning function to use
    :return: str: processed text
    '''
    for func in funcs:
        text = func(text)
    text = text.strip()
    return text


keywords = {'tag_info': set(preprocess(i) for i in key_info),
            'tag_skill': set(preprocess(i) for i in key_skill),
            'tag_exp': set(preprocess(i) for i in key_exp),
            'tag_edu': set(preprocess(i) for i in key_edu),
            'tag_other': set(preprocess(i) for i in
                             key_award.union(key_cert).union(key_pub).union(key_ref).union(key_sum).union(key_obj))}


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
    boxes = dict()
    set_of_lines = set()

    for tag in cv:
        loc = tag['rect']
        value = tag['value']
        sorted_index = sorted(range(len(loc)), key=lambda k: cmp_to_key(__cmp_func)(loc[k]))
        conf = tag['graphcnn_confidence']
        indexes = range(len(sorted_index))
        act_index_boxes = []
        find_a_hook = None
        for i in indexes:
            l_i = sorted_index[i]

            if conf[l_i] < settings[tag['name']] and tag['line'][l_i] in set_of_lines:
                continue
            if tag['name'] == 'tag_info' and loc[i][0] > 2500:
                continue

            if i == 0:
                forward = 499
                try:
                    l_i_plus = sorted_index[i + 1]
                    backward = manhattan_distances([loc[l_i][:2]], [loc[l_i_plus][:2]])[0][0]
                except:
                    backward = 0.0
            elif 0 < i < len(indexes) - 1:
                l_i_plus = sorted_index[i + 1]
                l_i_min = sorted_index[i - 1]
                forward = manhattan_distances([loc[l_i][:2]], [loc[l_i_min][:2]])[0][0]
                backward = manhattan_distances([loc[l_i][:2]], [loc[l_i_plus][:2]])[0][0]
            else:
                l_i_min = sorted_index[i - 1]
                forward = manhattan_distances([loc[l_i][:2]], [loc[l_i_min][:2]])[0][0]
                backward = 499

            if (forward <= 300 or backward <= 300) and (forward < 500 and backward < 500):
                act_index_boxes.append(loc[l_i])

            set_of_lines.add(tag['line'][l_i])
            if preprocess(value[l_i]) in keywords[tag['name']]:
                find_a_hook = loc[l_i]
                act_index_boxes.append(loc[l_i])

        if find_a_hook and tag['name'] != 'tag_exp':
            act_index_boxes = [i for i in act_index_boxes if manhattan_distances([i], [find_a_hook])[0][0] < 1000]

        if tag['name'] == 'tag_exp':
            if find_a_hook:
                x_mean = np.mean([i[1] for i in act_index_boxes + 3 * [find_a_hook]])
                x_mean_end = np.mean([i[-1] for i in act_index_boxes + 3 * [find_a_hook]])
            else:
                x_mean = np.mean([i[1] for i in act_index_boxes])
                x_mean_end = np.mean([i[1] for i in act_index_boxes])

            act_index_boxes = [i for i in act_index_boxes if abs(i[1] - x_mean) * 1.0 / x_mean < 0.3
                               or abs(i[-1] - x_mean_end) * 1.0 / x_mean_end < 0.3]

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


def grouper(iterable, texts, interval=2):
    prev = None
    group = []
    charactors = "a-z0-9A-Z_ÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠàáâãèéêìíòóôõùúăđĩũơƯĂẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼỀỀỂưăạảấầẩẫậắằẳẵặẹẻẽềềểỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪễệỉịọỏốồổỗộớờởỡợụủứừỬỮỰỲỴÝỶỸửữựỳỵỷỹ"
    for item in iterable:

        if not prev or (abs(item[0][0] - prev[0][0]) <= interval and (item[0][1] - prev[0][-1]) < 100 and re.match(
                "^[\s%s:]+.*" % charactors, texts[item[1]])):
            group.append(item)
        else:
            yield group
            group = [item]
        prev = item
    if group:
        yield group


def join_text(tag, is_sorted=False):
    texts, bboxes, cons = list(zip(*tag))
    bboxes = list(zip(bboxes, range(len(bboxes))))
    heights = list()
    for bbox in bboxes:
        y1, x1, y2, x2 = bbox[0]
        heights.append(1.0 * (y2 - y1))
    median_height = np.mean(heights) / 2  # Find half of the median height
    bboxes_list = sorted(bboxes, key=lambda k: cmp_to_key(__cmp_func)(
        k[0]))  # Sort the bounding boxes based on y1 coordinate ( y of the left-top coordinate )
    combined_bboxes = grouper(bboxes_list, texts, median_height)  # Group the bounding boxes
    outputs = []
    for group in combined_bboxes:
        # group = sorted(group, key=lambda k: k[0][1])
        unzip_group, _ = list(zip(*group))
        x_min = min(unzip_group, key=lambda k: k[0])[0]  # Find min of x1
        x_max = max(unzip_group, key=lambda k: k[2])[2]  # Find max of x2
        y_min = min(unzip_group, key=lambda k: k[1])[1]  # Find min of y1
        y_max = max(unzip_group, key=lambda k: k[3])[3]  # Find max of y2
        l_con = []
        l_text = []
        for i in range(len(group)):
            index = group[i][1]
            l_con.append(cons[index])
            l_text.append(texts[index])
        outputs.append([" ".join(l_text), [y_min, x_min, y_max, x_max], np.mean(l_con)])
    if is_sorted:
        return sorted(outputs, key=lambda k: cmp_to_key(__cmp_func)(k[1]))
    else:
        return outputs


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
        ls_inside = []
        for item in cv:
            if item['name'] == tag:
                for i in range(len(item['rect'])):
                    if item['rect'][i][0] < 2000 and item['graphcnn_confidence'][i] > settings[tag]:
                        rs += [item['rect'][i]]
                        vs += [item['value'][i]]
                        cons += [item['graphcnn_confidence'][i]]
                        ls += [item['line'][i]]
                        ls_inside += [item['line'][i]]

        if len(cons) <= ENALBE_RULE_THRESHOLD[tag]:
            rs = []
            vs = []
            cons = []
            offset = 20
            ls_inside = []
            for i in range(len(values)):
                if is_in_box(rects[i], boxes[tag], offset=offset) \
                        and (lines[i] not in set(ls_inside)) \
                        and graphcnn_confidences[i] > settings[tag]:
                    vs.append(values[i])
                    rs.append(rects[i])
                    ls.append(lines[i])
                    ls_inside.append(lines[i])
                    cons.append(graphcnn_confidences[i])

        sorted_index = sorted(range(len(rs)), key=lambda k: cmp_to_key(__cmp_func)(rs[k]))
        result[tag] = []
        for i in sorted_index:
            result[tag].append([vs[i], rs[i], cons[i]])

    output = {}
    for tag in result:
        if len(result[tag]) == 0:
            continue
            # if tag == "tag_info":
            #    buf = join_text(result[tag], is_sorted=True)
            # else:
        buf = join_text(result[tag])
        find_a_hook = None

        find_a_hook_other = None
        other_set = set()
        for s in keywords:
            if s != tag:
                other_set = other_set.union(keywords[s])

        for i in range(len(buf)):
            text, rec, _ = buf[i]
            if preprocess(text) in keywords[tag] and find_a_hook is None:
                find_a_hook = i
            if find_a_hook is not None and preprocess(text) in other_set:
                find_a_hook_other = i

        if find_a_hook is not None and find_a_hook_other:
            output[tag] = buf[find_a_hook:find_a_hook_other]
        elif find_a_hook is not None:
            output[tag] = buf[find_a_hook:]
        else:
            output[tag] = buf

    return output


if __name__ == '__main__':
    json_input = {
        'text_line0': {'value': 'LE MINH KHOI', 'location': [1636, 26, 1670, 160], 'label': 'None', 'tag': 'None'},
        'text_line1': {'value': 'Contact', 'location': [1699, 26, 1721, 70], 'label': 'None', 'tag': 'None'},
        'text_line2': {'value': 'Address', 'location': [1731, 26, 1746, 66], 'label': 'None', 'tag': 'None'},
        'text_line3': {'value': '1/40 Út tịch , Tân Bình, TP HCM', 'location': [1742, 26, 1759, 166],
                       'label': 'None', 'tag': 'None'},
        'text_line4': {'value': 'Phone', 'location': [1769, 26, 1784, 57], 'label': 'None', 'tag': 'None'},
        'text_line5': {'value': '0333619316', 'location': [1779, 26, 1796, 81], 'label': 'None', 'tag': 'None'},
        'text_line6': {'value': 'Email', 'location': [1806, 26, 1821, 52], 'label': 'None', 'tag': 'None'},
        'text_line7': {'value': 'khoi.kioto@gmail.com', 'location': [1817, 26, 1834, 122], 'label': 'None',
                       'tag': 'None'},
        'text_line8': {'value': 'Additional Skills', 'location': [1865, 26, 1887, 116], 'label': 'None', 'tag': 'None'},
        'text_line9': {'value': '- Javascript, HTML5, CSS', 'location': [1896, 26, 1913, 141], 'label': 'None',
                       'tag': 'None'},
        'text_line10': {'value': '- Reactjs, Angular', 'location': [1908, 26, 1925, 104], 'label': 'None',
                        'tag': 'None'},
        'text_line11': {'value': '- Karma , Jasmine', 'location': [1921, 26, 1938, 105], 'label': 'None',
                        'tag': 'None'},
        'text_line12': {'value': '- Git , Bitbuket etc', 'location': [1933, 26, 1950, 104], 'label': 'None',
                        'tag': 'None'},
        'text_line13': {'value': 'Professional Summary', 'location': [1421, 221, 1443, 348], 'label': 'None',
                        'tag': 'None'},
        'text_line14': {'value': 'I am software engineer with over 3 years of experience working with',
                        'location': [1445, 227, 1462, 520], 'label': 'None', 'tag': 'None'},
        'text_line15': {'value': "javascript , angular and reactjs , With the things I've learned and",
                        'location': [1457, 227, 1474, 504], 'label': 'None', 'tag': 'None'},
        'text_line16': {'value': "accumulated, I hope it will work best when I'm in a new environment",
                        'location': [1470, 227, 1487, 519], 'label': 'None', 'tag': 'None'},
        'text_line17': {'value': 'Work Experience', 'location': [1500, 221, 1522, 318], 'label': 'None', 'tag': 'None'},
        'text_line18': {'value': '11/2016 - 11/2017', 'location': [1524, 467, 1541, 547], 'label': 'None',
                        'tag': 'None'},
        'text_line19': {'value': 'FPT Software', 'location': [1538, 227, 1553, 293], 'label': 'None', 'tag': 'None'},
        'text_line20': {'value': 'Project Name : Organ transplant', 'location': [1549, 227, 1566, 368], 'label': 'None',
                        'tag': 'None'},
        'text_line21': {'value': 'Duration: 01/2016 - 11/2017', 'location': [1561, 227, 1578, 350], 'label': 'None',
                        'tag': 'None'},
        'text_line22': {'value': 'Description: viscera management and store information of patient',
                        'location': [1574, 227, 1591, 509], 'label': 'None', 'tag': 'None'},
        'text_line23': {'value': 'Role: Junior Angular', 'location': [1586, 227, 1603, 315], 'label': 'None',
                        'tag': 'None'},
        'text_line24': {'value': 'Team Size: 4', 'location': [1599, 227, 1616, 285], 'label': 'None', 'tag': 'None'},
        'text_line25': {'value': 'Technical: Angular 2+, .net', 'location': [1611, 227, 1628, 344], 'label': 'None',
                        'tag': 'None'},
        'text_line26': {'value': '3/2018 - Now', 'location': [1636, 489, 1653, 547], 'label': 'None', 'tag': 'None'},
        'text_line27': {'value': 'Saigon Technology Solution (STS)', 'location': [1651, 227, 1666, 393],
                        'label': 'None', 'tag': 'None'},
        'text_line28': {'value': 'Project Name : IdealPos', 'location': [1661, 227, 1678, 332], 'label': 'None',
                        'tag': 'None'},
        'text_line29': {'value': 'Duration: 03/2018 - 6/2018', 'location': [1674, 227, 1691, 344], 'label': 'None',
                        'tag': 'None'},
        'text_line30': {'value': 'Description: POS machine management project for Australian customers',
                        'location': [1686, 227, 1703, 541], 'label': 'None', 'tag': 'None'},
        'text_line31': {'value': 'Role: Middle Angular', 'location': [1699, 227, 1716, 318], 'label': 'None',
                        'tag': 'None'},
        'text_line32': {'value': 'Team Size: 6', 'location': [1711, 227, 1728, 285], 'label': 'None', 'tag': 'None'},
        'text_line33': {'value': 'Technical: Angular 4, .net', 'location': [1724, 227, 1741, 338], 'label': 'None',
                        'tag': 'None'}, 'text_line34': {'value': '===================================================',
                                                        'location': [1736, 227, 1753, 525], 'label': 'None',
                                                        'tag': 'None'},
        'text_line35': {'value': 'Project Name : STS Internal', 'location': [1749, 227, 1766, 349], 'label': 'None',
                        'tag': 'None'},
        'text_line36': {'value': 'Duration: 06/2018 - 11/2018', 'location': [1761, 227, 1778, 350], 'label': 'None',
                        'tag': 'None'},
        'text_line37': {'value': 'Description: intranet management internal', 'location': [1774, 227, 1791, 416],
                        'label': 'None', 'tag': 'None'},
        'text_line38': {'value': 'Role: Middle Angular', 'location': [1786, 227, 1803, 318], 'label': 'None',
                        'tag': 'None'},
        'text_line39': {'value': 'Team Size: 4', 'location': [1799, 227, 1816, 285], 'label': 'None', 'tag': 'None'},
        'text_line40': {'value': 'Technical: Angular 4, .net core', 'location': [1811, 227, 1828, 359], 'label': 'None',
                        'tag': 'None'}, 'text_line41': {'value': '===================================================',
                                                        'location': [1824, 227, 1841, 525], 'label': 'None',
                                                        'tag': 'None'},
        'text_line42': {'value': 'Project Name : PngClaims', 'location': [1836, 227, 1853, 342], 'label': 'None',
                        'tag': 'None'},
        'text_line43': {'value': 'Duration: 11/2018 - 02/2019', 'location': [1849, 227, 1866, 350], 'label': 'None',
                        'tag': 'None'},
        'text_line44': {'value': 'Description: insurance management from claims of vehicle victims',
                        'location': [1861, 227, 1878, 512], 'label': 'None', 'tag': 'None'},
        'text_line45': {'value': 'Role: Middle Angular', 'location': [1874, 227, 1891, 318], 'label': 'None',
                        'tag': 'None'},
        'text_line46': {'value': 'Team Size: 4', 'location': [1886, 227, 1903, 285], 'label': 'None', 'tag': 'None'},
        'text_line47': {'value': 'Technical: Angular 7, .net core', 'location': [1899, 227, 1916, 359], 'label': 'None',
                        'tag': 'None'}, 'text_line48': {'value': '===================================================',
                                                        'location': [1911, 227, 1928, 525], 'label': 'None',
                                                        'tag': 'None'},
        'text_line49': {'value': "Project Name : Kaercher's", 'location': [1924, 227, 1941, 341], 'label': 'None',
                        'tag': 'None'},
        'text_line50': {'value': 'Duration: 02/2019 - 09/2019', 'location': [1936, 227, 1953, 350], 'label': 'None',
                        'tag': 'None'},
        'text_line51': {'value': 'Description: network intranet management', 'location': [1949, 227, 1966, 410],
                        'label': 'None', 'tag': 'None'},
        'text_line52': {'value': 'Role: Middle Reactjs', 'location': [1961, 227, 1978, 317], 'label': 'None',
                        'tag': 'None'},
        'text_line53': {'value': 'Team Size: 14', 'location': [1974, 227, 1991, 290], 'label': 'None', 'tag': 'None'},
        'text_line54': {'value': 'Technical: Reactjs, .net core', 'location': [1986, 227, 2003, 351], 'label': 'None',
                        'tag': 'None'}, 'text_line55': {'value': '===================================================',
                                                        'location': [1999, 227, 2016, 525], 'label': 'None',
                                                        'tag': 'None'},
        'text_line56': {'value': 'Project Name : 3D Building', 'location': [2011, 227, 2028, 344], 'label': 'None',
                        'tag': 'None'},
        'text_line57': {'value': 'Duration: 09/2019 - now', 'location': [2024, 227, 2041, 332], 'label': 'None',
                        'tag': 'None'},
        'text_line58': {'value': 'Description: 3d management', 'location': [2036, 227, 2053, 352], 'label': 'None',
                        'tag': 'None'},
        'text_line59': {'value': 'Role: Middle Reactjs , Teamleader of FE', 'location': [2049, 227, 2066, 403],
                        'label': 'None', 'tag': 'None'},
        'text_line60': {'value': 'Team Size: 16', 'location': [2061, 227, 2078, 290], 'label': 'None', 'tag': 'None'},
        'text_line61': {'value': 'Technical: Reactjs, .net core , 3D BIM', 'location': [2074, 227, 2091, 391],
                        'label': 'None', 'tag': 'None'},
        'text_line62': {'value': 'Education', 'location': [2116, 221, 2138, 278], 'label': 'None', 'tag': 'None'},
        'text_line63': {'value': '11/2016 - 11 /2017', 'location': [3538, 464, 3555, 547], 'label': 'None',
                        'tag': 'None'},
        'text_line64': {'value': 'FPT Aptech', 'location': [3552, 227, 3568, 284], 'label': 'None', 'tag': 'None'},
        'text_line65': {'value': 'Languages', 'location': [3606, 221, 3628, 284], 'label': 'None', 'tag': 'None'},
        'text_line66': {'value': 'English', 'location': [3630, 227, 3647, 259], 'label': 'None', 'tag': 'None'},
        'text_line67': {'value': '— Good working knowledge', 'location': [3630, 323, 3647, 451], 'label': 'None',
                        'tag': 'None'},
        'text_line68': {'value': 'Powered by TCPDF (www.tcpdf.org)', 'location': [4314, 2, 4315, 19], 'label': 'None',
                        'tag': 'None'}, 'name': 'Le_Minh_Khoi_OFF_CV_1570357141.json'}

    predicted = [{'name': 'tag_info',
                  'value': ['LE MINH KHOI', 'Contact', 'Address', '1/40 Út tịch , Tân Bình, TP HCM', 'Phone',
                            '0333619316', 'Email', 'khoi.kioto@gmail.com', 'Role: Middle Angular',
                            'Technical: Angular 4, .net', '===================================================',
                            'Duration: 06/2018 - 11/2018', 'Description: intranet management internal',
                            'Role: Middle Angular'],
                  'line': ['text_line0', 'text_line1', 'text_line2', 'text_line3', 'text_line4', 'text_line5',
                           'text_line6', 'text_line7', 'text_line31', 'text_line33', 'text_line34', 'text_line36',
                           'text_line37', 'text_line38'],
                  'rect': [[1636, 26, 1671, 161], [1699, 26, 1722, 71], [1731, 26, 1747, 67], [1742, 26, 1760, 167],
                           [1769, 26, 1785, 58], [1779, 26, 1797, 82], [1806, 26, 1822, 53], [1817, 26, 1835, 123],
                           [1699, 227, 1717, 319], [1724, 227, 1742, 339], [1736, 227, 1754, 526],
                           [1761, 227, 1779, 351], [1774, 227, 1792, 417], [1786, 227, 1804, 319]],
                  'graphcnn_confidence': [0.9997182, 1.0, 0.99999905, 0.999999, 0.99961334, 0.9958968, 0.9534813,
                                          0.70607454, 0.80059963, 0.66028535, 0.997563, 0.88083464, 0.9810001,
                                          0.5574493]}, {'name': 'tag_skill',
                                                        'value': ['Additional Skills', '- Javascript, HTML5, CSS',
                                                                  '- Reactjs, Angular', '- Karma , Jasmine',
                                                                  '- Git , Bitbuket etc', 'Team Size: 4',
                                                                  'Technical: Angular 4, .net core',
                                                                  '===================================================',
                                                                  'Project Name : PngClaims',
                                                                  'Duration: 11/2018 - 02/2019',
                                                                  'Description: insurance management from claims of vehicle victims',
                                                                  'Role: Middle Angular', 'Team Size: 4',
                                                                  'Technical: Angular 7, .net core',
                                                                  '===================================================',
                                                                  'Duration: 02/2019 - 09/2019',
                                                                  'Description: network intranet management',
                                                                  'Role: Middle Reactjs', 'Team Size: 14',
                                                                  'Technical: Reactjs, .net core'],
                                                        'line': ['text_line8', 'text_line9', 'text_line10',
                                                                 'text_line11', 'text_line12', 'text_line39',
                                                                 'text_line40', 'text_line41', 'text_line42',
                                                                 'text_line43', 'text_line44', 'text_line45',
                                                                 'text_line46', 'text_line47', 'text_line48',
                                                                 'text_line50', 'text_line51', 'text_line52',
                                                                 'text_line53', 'text_line54'],
                                                        'rect': [[1865, 26, 1888, 117], [1896, 26, 1914, 142],
                                                                 [1908, 26, 1926, 105], [1921, 26, 1939, 106],
                                                                 [1933, 26, 1951, 105], [1799, 227, 1817, 286],
                                                                 [1811, 227, 1829, 360], [1824, 227, 1842, 526],
                                                                 [1836, 227, 1854, 343], [1849, 227, 1867, 351],
                                                                 [1861, 227, 1879, 513], [1874, 227, 1892, 319],
                                                                 [1886, 227, 1904, 286], [1899, 227, 1917, 360],
                                                                 [1911, 227, 1929, 526], [1936, 227, 1954, 351],
                                                                 [1949, 227, 1967, 411], [1961, 227, 1979, 318],
                                                                 [1974, 227, 1992, 291], [1986, 227, 2004, 352]],
                                                        'graphcnn_confidence': [0.9999893, 0.99714565, 0.9848419,
                                                                                0.6617623, 0.9597608, 0.4376095,
                                                                                0.6837044, 0.46027902, 0.50470597,
                                                                                0.78493416, 0.80477893, 0.9671947,
                                                                                0.6457647, 0.79243153, 0.72059464,
                                                                                0.7900065, 0.60830784, 0.5027242,
                                                                                0.5655905, 0.38045758]},
                 {'name': 'tag_exp',
                  'value': ['Work Experience', '11/2016 - 11/2017', 'FPT Software', 'Project Name : Organ transplant',
                            'Duration: 01/2016 - 11/2017',
                            'Description: viscera management and store information of patient', 'Role: Junior Angular',
                            'Team Size: 4', 'Technical: Angular 2+, .net', '3/2018 - Now',
                            'Saigon Technology Solution (STS)', 'Project Name : IdealPos', 'Duration: 03/2018 - 6/2018',
                            'Description: POS machine management project for Australian customers', 'Team Size: 6',
                            'Project Name : STS Internal', '===================================================',
                            'Duration: 09/2019 - now', 'Description: 3d management',
                            'Role: Middle Reactjs , Teamleader of FE', 'Team Size: 16',
                            'Technical: Reactjs, .net core , 3D BIM', '11/2016 - 11 /2017'],
                  'line': ['text_line17', 'text_line18', 'text_line19', 'text_line20', 'text_line21', 'text_line22',
                           'text_line23', 'text_line24', 'text_line25', 'text_line26', 'text_line27', 'text_line28',
                           'text_line29', 'text_line30', 'text_line32', 'text_line35', 'text_line55', 'text_line57',
                           'text_line58', 'text_line59', 'text_line60', 'text_line61', 'text_line63'],
                  'rect': [[1500, 221, 1523, 319], [1524, 467, 1542, 548], [1538, 227, 1554, 294],
                           [1549, 227, 1567, 369], [1561, 227, 1579, 351], [1574, 227, 1592, 510],
                           [1586, 227, 1604, 316], [1599, 227, 1617, 286], [1611, 227, 1629, 345],
                           [1636, 489, 1654, 548], [1651, 227, 1667, 394], [1661, 227, 1679, 333],
                           [1674, 227, 1692, 345], [1686, 227, 1704, 542], [1711, 227, 1729, 286],
                           [1749, 227, 1767, 350], [1999, 227, 2017, 526], [2024, 227, 2042, 333],
                           [2036, 227, 2054, 353], [2049, 227, 2067, 404], [2061, 227, 2079, 291],
                           [2074, 227, 2092, 392], [3538, 464, 3556, 548]],
                  'graphcnn_confidence': [0.9932571, 0.9809362, 0.9998238, 0.9763044, 0.99979645, 0.99783987,
                                          0.99171907, 0.9982861, 0.9970355, 0.92995375, 0.9947841, 0.94255704,
                                          0.81758475, 0.9911829, 0.5398605, 0.6124498, 0.60720307, 0.6128311,
                                          0.64040065, 0.49991196, 0.4700611, 0.5211835, 0.75744236]},
                 {'name': 'tag_edu', 'value': ['Education', 'FPT Aptech'], 'line': ['text_line62', 'text_line64'],
                  'rect': [[2116, 221, 2139, 279], [3552, 227, 3569, 285]],
                  'graphcnn_confidence': [0.97158694, 0.69205636]}]

    tag = rules(json_input, predicted)
    for t in tag:
        print("+" * 10 + t + "+" * 10)
        for v in tag[t]:
            print(v[0])
