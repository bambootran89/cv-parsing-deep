from typing import Dict

__author__ = 'bamboo'
from functools import cmp_to_key
from sklearn.metrics.pairwise import manhattan_distances
import numpy as np
import re
import copy
from Levenshtein import ratio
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



def get_limit_box(cv): # confirmed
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
    if len(box) == 0:
        return False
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


def rule_check_tag(tag, value):
    if tag == 'tag_info':
        for w in ['email', 'phone', 'gender', 'name', 'mobile']:
            if w in value.lower():
                return True
    if tag == 'tag_edu':
        for w in ['University', 'GPA', 'Major', 'Academy', 'Degree', 'MSc', 'BSc', "Phd", "B.S", "M.S"]:
            if w in value:
                return True
    if tag == 'tag_exp':
        for w in ['Company', 'LTD', 'Position', 'Project', 'Junior', 'Developer', 'Engineer', 'startup', 'Commercial', 'Roles', 'duties']:
            if w in value:
                return True

    return False


def rules(json_input, predicted):
    cv = []
    tags_name = ['tag_info', 'tag_edu', 'tag_skill', 'tag_exp']
    for tag in tags_name:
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
    accepted_lines =  []

    for tag in tags_name:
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

        accepted_lines+=ls_inside
        if True: # len(cons) <= ENALBE_RULE_THRESHOLD[tag]:
            # rs = []
            # vs = []
            # cons = []
            offset = 20
            ls_inside = set()
            for i in range(len(values)):
                if (is_in_box(rects[i], boxes.get(tag, []), offset=offset) \
                        and (lines[i] not in ls_inside) \
                        and graphcnn_confidences[i] > settings[tag]) or rule_check_tag(tag, values[i]):
                    vs.append(values[i])
                    rs.append(rects[i])
                    ls.append(lines[i])
                    ls_inside.add(lines[i])
                    cons.append(graphcnn_confidences[i])
            accepted_lines+=list(ls_inside)
        sorted_index = sorted(range(len(rs)), key=lambda k: cmp_to_key(__cmp_func)(rs[k]))
        result[tag] = []
        for i in sorted_index:
            result[tag].append([vs[i], rs[i], cons[i]])


    if len(rects) == 0:
        return {}
    iqr_score_high = np.percentile([r[2] - r[0] for r in rects], [75 ,25])[0]
    add_info = [(values[i], rects[i], graphcnn_confidences[i]) for i in range(len(values))
                            if (lines[i] not in accepted_lines) and (rects[i][2] - rects[i][0] > iqr_score_high)] + result.get('tag_info', [])

    if len(add_info)>0:
        add_info[0] = ("%s %s" % ("name", add_info[0][0]),add_info[0][1], add_info[0][2] )
        result['tag_info'] = add_info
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
    json_input = {'text_line0': {'value': 'Cory Hai Ha', 'location': [99, 243, 124, 415], 'tag': 'None'},
                  'text_line1': {'value': 'Professional Summary', 'location': [162, 21, 174, 155], 'tag': 'None'},
                  'text_line2': {'value': 'Meticulous and knowledgeable Compliance Management with a 20-year', 'location': [187, 21, 201, 364], 'tag': 'None'},
                  'text_line3': {'value': 'record of success in policy development, program management, risk', 'location': [202, 21, 217, 344], 'tag': 'None'},
                  'text_line4': {'value': 'mitigation, and operational planning. Proficient in maintaining regulatory', 'location': [219, 21, 233, 371], 'tag': 'None'},
                  'text_line5': {'value': 'compliance and correcting systemic issues in collaboration with business', 'location': [234, 21, 249, 365], 'tag': 'None'},
                  'text_line6': {'value': 'managers. Team-focused, consistent and diplomatic with a focus on building', 'location': [251, 21, 265, 385], 'tag': 'None'},
                  'text_line7': {'value': 'strategic alliances and enhancing company standing.', 'location': [267, 21, 281, 271], 'tag': 'None'},
                  'text_line8': {'value': 'Work History', 'location': [327, 21, 338, 101], 'tag': 'None'},
                  'text_line9': {'value': 'CANDLE DAY SPA LLC - Management Intern', 'location': [350, 21, 365, 252], 'tag': 'None'},
                  'text_line10': {'value': 'Frederick, MD United States', 'location': [367, 21, 381, 160], 'tag': 'None'},
                  'text_line11': {'value': '01/2015 - Current', 'location': [383, 21, 397, 102], 'tag': 'None'},
                  'text_line12': {'value': 'Recruited, hired and trained all staff, providing direct supervision,', 'location': [402, 59, 416, 375], 'tag': 'None'},
                  'text_line13': {'value': 'ongoing staff development and continuing education to employees', 'location': [418, 59, 433, 377], 'tag': 'None'},
                  'text_line14': {'value': 'Monitored service capabilities and collaborated cross-functionally to', 'location': [434, 59, 448, 383], 'tag': 'None'},
                  'text_line15': {'value': 'ensure needs were met and escalated issues were resolved', 'location': [451, 59, 465, 336], 'tag': 'None'},
                  'text_line16': {'value': 'Coordinated weekly meetings for internal and external groups,', 'location': [466, 59, 481, 358], 'tag': 'None'},
                  'text_line17': {'value': 'including teleconferences and videoconferences, interacting with all', 'location': [483, 59, 497, 380], 'tag': 'None'},
                  'text_line18': {'value': 'levels of management', 'location': [498, 59, 513, 164], 'tag': 'None'},
                  'text_line19': {'value': 'Oversaw periodic safety inspections, patrol service and immediate', 'location': [515, 59, 529, 374], 'tag': 'None'},
                  'text_line20': {'value': 'response to all safety-security situations', 'location': [531, 59, 545, 249], 'tag': 'None'},
                  'text_line21': {'value': 'Employed effective time management when dealing with', 'location': [547, 59, 561, 331], 'tag': 'None'},
                  'text_line22': {'value': 'coordination and accountability around personnel and security assets', 'location': [563, 59, 577, 389], 'tag': 'None'},
                  'text_line23': {'value': 'Directed, provided guidance, and monitored the performance of less', 'location': [579, 59, 594, 384], 'tag': 'None'},
                  'text_line24': {'value': 'experienced support engineers and in-house operational personnel', 'location': [595, 59, 609, 375], 'tag': 'None'},
                  'text_line25': {'value': 'supporting customer deployment and operations', 'location': [612, 59, 626, 293], 'tag': 'None'},
                  'text_line26': {'value': 'Charged with staffing, performance management, and reviews,', 'location': [627, 59, 642, 359], 'tag': 'None'},
                  'text_line27': {'value': 'coaching, mentoring, salary development, and budget allocations', 'location': [644, 59, 658, 368], 'tag': 'None'},
                  'text_line28': {'value': 'Maintained communication with management regarding the status of', 'location': [659, 59, 674, 389], 'tag': 'None'},
                  'text_line29': {'value': 'assigned responsibilities', 'location': [676, 59, 690, 177], 'tag': 'None'},
                  'text_line30': {'value': 'Kwang Sung Polymer TLD - HRIS Specialist', 'location': [713, 21, 727, 243], 'tag': 'None'}, 'text_line31': {'value': '2001 Rose St, California base', 'location': [730, 21, 744, 157], 'tag': 'None'}, 'text_line32': {'value': '01/2009 - 01/2014', 'location': [745, 21, 760, 102], 'tag': 'None'}, 'text_line33': {'value': 'Coordinated implementation of people-related services, policies, and', 'location': [765, 59, 779, 386], 'tag': 'None'}, 'text_line34': {'value': 'programs through departmental staff', 'location': [781, 59, 795, 237], 'tag': 'None'}, 'text_line35': {'value': 'Planned, monitored and appraised employee work results by training', 'location': [797, 59, 811, 390], 'tag': 'None'}, 'text_line36': {'value': 'managers to coach and discipline employees', 'location': [813, 59, 828, 271], 'tag': 'None'}, 'text_line37': {'value': 'coryha54@gmail.com', 'location': [163, 403, 177, 505], 'tag': 'None'}, 'text_line38': {'value': '(240) 537-8221', 'location': [179, 403, 193, 472], 'tag': 'None'}, 'text_line39': {'value': 'Frederick, MD 21703', 'location': [195, 403, 209, 506], 'tag': 'None'}, 'text_line40': {'value': 'Skills', 'location': [254, 403, 266, 438], 'tag': 'None'}, 'text_line41': {'value': 'Lead generation', 'location': [279, 416, 293, 494], 'tag': 'None'}, 'text_line42': {'value': 'Strategic planning and analysis', 'location': [295, 416, 309, 566], 'tag': 'None'}, 'text_line43': {'value': 'Reservations management', 'location': [311, 416, 325, 543], 'tag': 'None'}, 'text_line44': {'value': 'Safety and compliance', 'location': [327, 416, 341, 524], 'tag': 'None'}, 'text_line45': {'value': 'Conflict resolution', 'location': [343, 416, 358, 506], 'tag': 'None'}, 'text_line46': {'value': 'Recruitment', 'location': [359, 416, 373, 477], 'tag': 'None'}, 'text_line47': {'value': 'Human resources knowledge', 'location': [375, 416, 390, 557], 'tag': 'None'}, 'text_line48': {'value': 'Meeting preparation', 'location': [391, 416, 405, 516], 'tag': 'None'}, 'text_line49': {'value': 'Education', 'location': [488, 403, 500, 465], 'tag': 'None'}, 'text_line50': {'value': '10/2019', 'location': [513, 403, 527, 441], 'tag': 'None'}, 'text_line51': {'value': 'Universal College', 'location': [529, 403, 543, 493], 'tag': 'None'}, 'text_line52': {'value': 'Tampa, FL USA', 'location': [545, 403, 559, 481], 'tag': 'None'}, 'text_line53': {'value': 'Bachelor of Business: Operations', 'location': [561, 403, 575, 564], 'tag': 'None'}, 'text_line54': {'value': 'Management', 'location': [577, 403, 591, 470], 'tag': 'None'}, 'text_line55': {'value': 'Online (2019) Emphasis: Operation', 'location': [593, 403, 607, 570], 'tag': 'None'}, 'text_line56': {'value': 'Management & Organization (OMO)', 'location': [609, 403, 624, 579], 'tag': 'None'}, 'text_line57': {'value': 'Operation Strategy (OS)', 'location': [625, 403, 639, 519], 'tag': 'None'}, 'text_line58': {'value': 'Decision Making in Operations Management', 'location': [642, 403, 656, 617], 'tag': 'None'}, 'text_line59': {'value': '(DMOM) Product & Service Management', 'location': [657, 403, 672, 601], 'tag': 'None'}, 'text_line60': {'value': '(PSM) Operation & Supply Chain', 'location': [674, 403, 688, 563], 'tag': 'None'}, 'text_line61': {'value': 'Management (OSCM) Inventory', 'location': [690, 403, 704, 558], 'tag': 'None'}, 'text_line62': {'value': 'Management (IM) Operation Scheduling', 'location': [706, 403, 720, 596], 'tag': 'None'}, 'text_line63': {'value': '(OS) Management of Quality (MQ) Facilities', 'location': [722, 403, 736, 614], 'tag': 'None'}, 'text_line64': {'value': 'Planning & Management', 'location': [738, 403, 752, 526], 'tag': 'None'}, 'text_line65': {'value': 'Ashbourne University', 'location': [775, 403, 790, 514], 'tag': 'None'}, 'text_line66': {'value': 'London UK', 'location': [792, 403, 806, 464], 'tag': 'None'}, 'text_line67': {'value': 'MBA: Business Administration And', 'location': [808, 403, 822, 576], 'tag': 'None'}, 'text_line68': {'value': 'Improved office efficiency by effectively managing internal', 'location': [835, 59, 849, 339], 'tag': 'None'}, 'text_line69': {'value': 'communications and correspondence', 'location': [851, 59, 865, 237], 'tag': 'None'}, 'text_line70': {'value': 'Designed and introduced leadership development, coaching, and', 'location': [867, 59, 881, 368], 'tag': 'None'}, 'text_line71': {'value': 'team management model, resulting in a promotion of employees into', 'location': [883, 59, 897, 388], 'tag': 'None'}, 'text_line72': {'value': 'increased levels of responsibility', 'location': [899, 59, 914, 215], 'tag': 'None'}, 'text_line73': {'value': 'Recruited, hired and trained all staff, providing direct supervision,', 'location': [915, 59, 929, 375], 'tag': 'None'}, 'text_line74': {'value': 'ongoing staff development and continuing education to employees', 'location': [932, 59, 946, 377], 'tag': 'None'}, 'text_line75': {'value': 'Implemented employee engagement and development activities,', 'location': [947, 59, 962, 366], 'tag': 'None'}, 'text_line76': {'value': 'presentations and training to maximize productivity and, the', 'location': [964, 59, 978, 349], 'tag': 'None'}, 'text_line77': {'value': 'workforce', 'location': [979, 59, 994, 110], 'tag': 'None'}, 'text_line78': {'value': 'Executed integrated recruiting campaign across multiple media', 'location': [996, 59, 1010, 360], 'tag': 'None'}, 'text_line79': {'value': 'channels', 'location': [1012, 59, 1026, 103], 'tag': 'None'}, 'text_line80': {'value': 'Supported executive decision-making by reporting on metrics and', 'location': [1028, 59, 1042, 373], 'tag': 'None'}, 'text_line81': {'value': 'recommending actionable improvements', 'location': [1044, 59, 1058, 255], 'tag': 'None'}, 'text_line82': {'value': 'Worked with HR management to devise and update policies based', 'location': [1060, 59, 1075, 376], 'tag': 'None'}, 'text_line83': {'value': 'on changing the industry and social trends', 'location': [1076, 59, 1090, 262], 'tag': 'None'}, 'text_line84': {'value': 'Lotte Mark Vietnam LLC - HRIS Administrator', 'location': [1108, 21, 1123, 255], 'tag': 'None'}, 'text_line85': {'value': 'Saigon City, Vietnam', 'location': [1125, 21, 1139, 123], 'tag': 'None'}, 'text_line86': {'value': '01/2007 - 01/2009', 'location': [1140, 21, 1155, 102], 'tag': 'None'}, 'text_line87': {'value': 'Communicated with customers daily to request information and', 'location': [1160, 59, 1174, 364], 'tag': 'None'}, 'text_line88': {'value': 'ensure completion of paperwork', 'location': [1176, 59, 1191, 215], 'tag': 'None'}, 'text_line89': {'value': 'Maintained and repaired facilities, equipment and tools to ensure', 'location': [1192, 59, 1206, 368], 'tag': 'None'}, 'text_line90': {'value': 'operational readiness, safety ,and cleanliness', 'location': [1208, 59, 1223, 273], 'tag': 'None'}, 'text_line91': {'value': 'Charged with staffing, performance management, and reviews,', 'location': [1224, 59, 1238, 359], 'tag': 'None'}, 'text_line92': {'value': 'coaching, mentoring, salary development and budget allocations', 'location': [1241, 59, 1255, 366], 'tag': 'None'}, 'text_line93': {'value': 'Facilitated training for associates through daily coaching and regular', 'location': [1256, 59, 1271, 385], 'tag': 'None'}, 'text_line94': {'value': 'business partnerships and performance appraisals', 'location': [1273, 59, 1287, 298], 'tag': 'None'}, 'text_line95': {'value': 'Provided effective resolutions to issues and escalated problems with', 'location': [1289, 59, 1303, 383], 'tag': 'None'}, 'text_line96': {'value': 'knowledgeable support and quality service', 'location': [1305, 59, 1319, 265], 'tag': 'None'}, 'text_line97': {'value': 'Organized projects by delegating tasks to appropriate personnel and', 'location': [1321, 59, 1335, 383], 'tag': 'None'}, 'text_line98': {'value': 'overseeing quality control duties', 'location': [1337, 59, 1352, 216], 'tag': 'None'}, 'text_line99': {'value': 'Management', 'location': [835, 403, 849, 470], 'tag': 'None'}, 'text_line100': {'value': 'Online (2003) Emphasis on Human', 'location': [851, 403, 865, 570], 'tag': 'None'}, 'text_line101': {'value': 'Resources (HR) Administration, Project', 'location': [867, 403, 881, 591], 'tag': 'None'}, 'text_line102': {'value': 'Management, (APM) Managerial Economics', 'location': [883, 403, 897, 615], 'tag': 'None'}, 'text_line103': {'value': ',(ME) Strategic Planning, ( SP ) Production', 'location': [899, 403, 914, 608], 'tag': 'None'}, 'text_line104': {'value': 'Managerial ( PM) Operations Management', 'location': [915, 403, 929, 611], 'tag': 'None'}, 'text_line105': {'value': '(& Management Information Systems (MIS)', 'location': [932, 403, 946, 614], 'tag': 'None'}, 'text_line106': {'value': 'Ashbourne University', 'location': [969, 403, 983, 514], 'tag': 'None'}, 'text_line107': {'value': 'London UK', 'location': [985, 403, 1000, 464], 'tag': 'None'}, 'text_line108': {'value': 'BBA: Business Administration ( 2001)', 'location': [1001, 403, 1015, 583], 'tag': 'None'},
                  'name': 'HR_Management_Operation_Management_Administration_office_1572835027.json'}
    predicted = [{'name': 'tag_exp', 'value': ['record of success in policy development, program management, risk', 'compliance and correcting systemic issues in collaboration with business', 'Work History', 'CANDLE DAY SPA LLC - Management Intern', 'Frederick, MD United States', '01/2015 - Current', 'Recruited, hired and trained all staff, providing direct supervision,', 'ongoing staff development and continuing education to employees', 'Monitored service capabilities and collaborated cross-functionally to', 'ensure needs were met and escalated issues were resolved', 'Coordinated weekly meetings for internal and external groups,', 'including teleconferences and videoconferences, interacting with all', 'levels of management', 'Oversaw periodic safety inspections, patrol service and immediate', 'response to all safety-security situations', 'Employed effective time management when dealing with', 'coordination and accountability around personnel and security assets', 'Directed, provided guidance, and monitored the performance of less', 'experienced support engineers and in-house operational personnel', 'supporting customer deployment and operations', 'Charged with staffing, performance management, and reviews,', 'coaching, mentoring, salary development, and budget allocations', 'Maintained communication with management regarding the status of', 'assigned responsibilities', 'Kwang Sung Polymer TLD - HRIS Specialist', '2001 Rose St, California base', '01/2009 - 01/2014', 'Coordinated implementation of people-related services, policies, and', 'programs through departmental staff', 'Planned, monitored and appraised employee work results by training', 'managers to coach and discipline employees', 'Safety and compliance', 'Conflict resolution', 'Recruitment', 'Human resources knowledge', 'Meeting preparation', 'Bachelor of Business: Operations', 'Management', 'Online (2019) Emphasis: Operation', 'Management & Organization (OMO)', 'Operation Strategy (OS)', 'Decision Making in Operations Management', '(DMOM) Product & Service Management', '(PSM) Operation & Supply Chain', 'Management (OSCM) Inventory', 'Management (IM) Operation Scheduling', '(OS) Management of Quality (MQ) Facilities', 'Planning & Management', 'Improved office efficiency by effectively managing internal', 'communications and correspondence', 'Designed and introduced leadership development, coaching, and', 'team management model, resulting in a promotion of employees into', 'increased levels of responsibility', 'Recruited, hired and trained all staff, providing direct supervision,', 'ongoing staff development and continuing education to employees', 'Implemented employee engagement and development activities,', 'presentations and training to maximize productivity and, the', 'workforce', 'Executed integrated recruiting campaign across multiple media', 'channels', 'Supported executive decision-making by reporting on metrics and', 'recommending actionable improvements', 'Worked with HR management to devise and update policies based', 'on changing the industry and social trends', 'Lotte Mark Vietnam LLC - HRIS Administrator', 'Saigon City, Vietnam', '01/2007 - 01/2009', 'Communicated with customers daily to request information and', 'ensure completion of paperwork', 'Maintained and repaired facilities, equipment and tools to ensure', 'operational readiness, safety ,and cleanliness', 'Charged with staffing, performance management, and reviews,', 'coaching, mentoring, salary development and budget allocations', 'Facilitated training for associates through daily coaching and regular', 'business partnerships and performance appraisals', 'Provided effective resolutions to issues and escalated problems with', 'knowledgeable support and quality service', 'Organized projects by delegating tasks to appropriate personnel and', 'overseeing quality control duties', 'Management', 'Online (2003) Emphasis on Human', 'Resources (HR) Administration, Project', 'Management, (APM) Managerial Economics', ',(ME) Strategic Planning, ( SP ) Production', 'Managerial ( PM) Operations Management', '(& Management Information Systems (MIS)', 'London UK'], 'line': ['text_line3', 'text_line5', 'text_line8', 'text_line9', 'text_line10', 'text_line11', 'text_line12', 'text_line13', 'text_line14', 'text_line15', 'text_line16', 'text_line17', 'text_line18', 'text_line19', 'text_line20', 'text_line21', 'text_line22', 'text_line23', 'text_line24', 'text_line25', 'text_line26', 'text_line27', 'text_line28', 'text_line29', 'text_line30', 'text_line31', 'text_line32', 'text_line33', 'text_line34', 'text_line35', 'text_line36', 'text_line44', 'text_line45', 'text_line46', 'text_line47', 'text_line48', 'text_line53', 'text_line54', 'text_line55', 'text_line56', 'text_line57', 'text_line58', 'text_line59', 'text_line60', 'text_line61', 'text_line62', 'text_line63', 'text_line64', 'text_line68', 'text_line69', 'text_line70', 'text_line71', 'text_line72', 'text_line73', 'text_line74', 'text_line75', 'text_line76', 'text_line77', 'text_line78', 'text_line79', 'text_line80', 'text_line81', 'text_line82', 'text_line83', 'text_line84', 'text_line85', 'text_line86', 'text_line87', 'text_line88', 'text_line89', 'text_line90', 'text_line91', 'text_line92', 'text_line93', 'text_line94', 'text_line95', 'text_line96', 'text_line97', 'text_line98', 'text_line99', 'text_line100', 'text_line101', 'text_line102', 'text_line103', 'text_line104', 'text_line105', 'text_line107'], 'rect': [[202, 21, 218, 345], [234, 21, 250, 366], [327, 21, 339, 102], [350, 21, 366, 253], [367, 21, 382, 161], [383, 21, 398, 103], [402, 59, 417, 376], [418, 59, 434, 378], [434, 59, 449, 384], [451, 59, 466, 337], [466, 59, 482, 359], [483, 59, 498, 381], [498, 59, 514, 165], [515, 59, 530, 375], [531, 59, 546, 250], [547, 59, 562, 332], [563, 59, 578, 390], [579, 59, 595, 385], [595, 59, 610, 376], [612, 59, 627, 294], [627, 59, 643, 360], [644, 59, 659, 369], [659, 59, 675, 390], [676, 59, 691, 178], [713, 21, 728, 244], [730, 21, 745, 158], [745, 21, 761, 103], [765, 59, 780, 387], [781, 59, 796, 238], [797, 59, 812, 391], [813, 59, 829, 272], [327, 416, 342, 525], [343, 416, 359, 507], [359, 416, 374, 478], [375, 416, 391, 558], [391, 416, 406, 517], [561, 403, 576, 565], [577, 403, 592, 471], [593, 403, 608, 571], [609, 403, 625, 580], [625, 403, 640, 520], [642, 403, 657, 618], [657, 403, 673, 602], [674, 403, 689, 564], [690, 403, 705, 559], [706, 403, 721, 597], [722, 403, 737, 615], [738, 403, 753, 527], [835, 59, 850, 340], [851, 59, 866, 238], [867, 59, 882, 369], [883, 59, 898, 389], [899, 59, 915, 216], [915, 59, 930, 376], [932, 59, 947, 378], [947, 59, 963, 367], [964, 59, 979, 350], [979, 59, 995, 111], [996, 59, 1011, 361], [1012, 59, 1027, 104], [1028, 59, 1043, 374], [1044, 59, 1059, 256], [1060, 59, 1076, 377], [1076, 59, 1091, 263], [1108, 21, 1124, 256], [1125, 21, 1140, 124], [1140, 21, 1156, 103], [1160, 59, 1175, 365], [1176, 59, 1192, 216], [1192, 59, 1207, 369], [1208, 59, 1224, 274], [1224, 59, 1239, 360], [1241, 59, 1256, 367], [1256, 59, 1272, 386], [1273, 59, 1288, 299], [1289, 59, 1304, 384], [1305, 59, 1320, 266], [1321, 59, 1336, 384], [1337, 59, 1353, 217], [835, 403, 850, 471], [851, 403, 866, 571], [867, 403, 882, 592], [883, 403, 898, 616], [899, 403, 915, 609], [915, 403, 930, 612], [932, 403, 947, 615], [985, 403, 1001, 465]], 'graphcnn_confidence': [0.5407192, 0.9944035, 0.9998979, 0.99998003, 0.9999502, 0.9999224, 0.99998486, 0.99999774, 0.99997485, 0.9999996, 0.99989134, 0.94554627, 0.9076289, 0.96608245, 0.9937217, 0.9915842, 0.999711, 0.9985451, 0.99952906, 0.9999839, 0.99947065, 0.9998757, 0.9995812, 0.9998264, 0.9997977, 0.999902, 0.99704397, 0.99997693, 0.99985474, 0.9996672, 0.9963243, 0.99022394, 0.98942214, 0.47262707, 0.98441285, 0.9632825, 0.6180918, 0.9988649, 0.9999386, 0.99999315, 0.9999537, 0.9999988, 0.99999505, 0.9999986, 0.9999553, 0.99986684, 0.9997953, 0.9997958, 0.986272, 0.99124724, 0.9640217, 0.9894255, 0.9941866, 0.9920934, 0.99895865, 0.9999589, 0.99987155, 0.99903786, 0.9998994, 0.99993074, 0.999996, 0.99999386, 0.99994755, 0.9950565, 0.99976355, 0.99854547, 0.999173, 0.99999046, 0.9999922, 0.99999386, 0.99999964, 0.99990803, 0.99999875, 0.9998793, 0.9999966, 0.9999997, 0.99998665, 0.99999934, 0.9999999, 0.8446446, 0.98047906, 0.9965488, 0.9952657, 0.99817395, 0.991376, 0.9821589, 0.58064795]}, {'name': 'tag_info', 'value': ['coryha54@gmail.com', '(240) 537-8221', 'Frederick, MD 21703'], 'line': ['text_line37', 'text_line38', 'text_line39'], 'rect': [[163, 403, 178, 506], [179, 403, 194, 473], [195, 403, 210, 507]], 'graphcnn_confidence': [0.938284, 0.9990674, 0.9963951]}, {'name': 'tag_skill', 'value': ['Skills', 'Lead generation', 'Strategic planning and analysis', 'Reservations management'], 'line': ['text_line40', 'text_line41', 'text_line42', 'text_line43'], 'rect': [[254, 403, 267, 439], [279, 416, 294, 495], [295, 416, 310, 567], [311, 416, 326, 544]], 'graphcnn_confidence': [0.99992627, 0.9995075, 0.9967236, 0.8940983]}, {'name': 'tag_edu', 'value': ['Education', '10/2019', 'Universal College', 'Tampa, FL USA', 'Ashbourne University', 'London UK', 'MBA: Business Administration And', 'Ashbourne University', 'BBA: Business Administration ( 2001)'], 'line': ['text_line49', 'text_line50', 'text_line51', 'text_line52', 'text_line65', 'text_line66', 'text_line67', 'text_line106', 'text_line108'], 'rect': [[488, 403, 501, 466], [513, 403, 528, 442], [529, 403, 544, 494], [545, 403, 560, 482], [775, 403, 791, 515], [792, 403, 807, 465], [808, 403, 823, 577], [969, 403, 984, 515], [1001, 403, 1016, 584]], 'graphcnn_confidence': [0.9964821, 0.99377984, 0.9606176, 0.71402436, 0.7001102, 0.7810292, 0.9591805, 0.7609848, 0.97850686]}]


    tag = rules(json_input, predicted)
    for t in tag:
        print("+" * 10 + t + "+" * 10)
        for v in tag[t]:
            print(v[0])
