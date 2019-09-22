__author__ = 'bamboo'
from functools import cmp_to_key
from sklearn.metrics.pairwise import manhattan_distances
import numpy as np
import re
from gensim.parsing.preprocessing import strip_non_alphanum, strip_punctuation, \
    strip_multiple_whitespaces, split_alphanum, strip_tags

from hireme.keywords import *

settings = {'tag_info': 0.8,
            'tag_skill': 0.8,
            'tag_exp': 0.9,
            'tag_edu': 0.8}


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
            'tag_other': set(preprocess(i) for i in key_award.union(key_cert).union(key_pub).union(key_ref).union(key_sum).union(key_obj))}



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
            if tag['name'] == 'tag_info' and loc[i][0] > 1000:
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

            if (forward <= 200 or backward <= 200) and (forward < 500 and backward < 500):
                act_index_boxes.append(loc[l_i])

            set_of_lines.add(tag['line'][l_i])
            if preprocess(value[l_i]) in keywords[tag['name']]:
                find_a_hook = loc[l_i]
                act_index_boxes.append(loc[l_i])

        if find_a_hook and tag['name'] != 'tag_exp':
            act_index_boxes = [i for i in act_index_boxes if manhattan_distances([i], [find_a_hook])[0][0] < 1000]

        if tag['name'] == 'tag_exp':
            if find_a_hook:
                x_mean = np.mean([i[1] for i in act_index_boxes + 3*[find_a_hook]])
            else:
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


def grouper(iterable, texts, interval=2):
    prev = None
    group = []
    charactors = "a-z0-9A-Z_ÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠàáâãèéêìíòóôõùúăđĩũơƯĂẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼỀỀỂưăạảấầẩẫậắằẳẵặẹẻẽềềểỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪễệỉịọỏốồổỗộớờởỡợụủứừỬỮỰỲỴÝỶỸửữựỳỵỷỹ"
    for item in iterable:

        if not prev or (abs(item[0][0] - prev[0][0]) <= interval and (item[0][1] - prev[0][-1]) < 100 and re.match(
                "^[\s%s]+.*" % charactors, texts[item[1]])):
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
        offset = 20
        ls_inside = []
        if tag == 'tag_info':
            for item in cv:
                if item['name'] == tag:
                    for i in range(len(item['rect'])):
                        if item['rect'][i][0] < 1000 and item['graphcnn_confidence'][i] > settings[tag]:
                            rs += [item['rect'][i]]
                            vs += [item['value'][i]]
                            cons += [item['graphcnn_confidence'][i]]
                            ls += [item['line'][i]]
                            ls_inside += [item['line'][i]]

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
        if len(result[tag])==0:
            continue
        if tag == "tag_info":
            buf = join_text(result[tag], is_sorted=True)
        else:
            buf = join_text(result[tag])

        find_a_hook = None

        find_a_hook_other = None
        other_set = set()
        for s in keywords:
            if s!=tag:
                other_set=other_set.union(keywords[s])

        for i in range(len(buf)):
            text, rec, _ = buf[i]
            if preprocess(text) in keywords[tag] and find_a_hook is None:
                find_a_hook=i
            if find_a_hook is not None and preprocess(text) in other_set:
                find_a_hook_other=i

        if find_a_hook is not None and find_a_hook_other:
            output[tag] = buf[find_a_hook:find_a_hook_other]
        elif find_a_hook is not None:
            output[tag] = buf[find_a_hook:]
        else:
            output[tag] = buf

    return output

'''
json_input = {'text_line0': {'value': 'NGUYEN MAI PHUONG THY', 'location': [43, 176, 65, 439], 'label': 'None', 'tag': 'None'}, 'text_line1': {'value': 'Digital Marketing', 'location': [65, 174, 88, 291], 'label': 'None', 'tag': 'None'}, 'text_line2': {'value': '0704593083', 'location': [104, 202, 120, 262], 'label': 'None', 'tag': 'None'}, 'text_line3': {'value': 'Octorber 26th 1993', 'location': [120, 202, 137, 292], 'label': 'None', 'tag': 'None'}, 'text_line4': {'value': 'thynguyen.2610@gmail.com', 'location': [138, 202, 154, 343], 'label': 'None', 'tag': 'None'}, 'text_line5': {'value': 'SKILLS', 'location': [202, 26, 221, 84], 'label': 'None', 'tag': 'None'}, 'text_line6': {'value': 'WORK EXPERIENCE', 'location': [202, 260, 221, 407], 'label': 'None', 'tag': 'None'}, 'text_line7': {'value': 'Google Webmaster tools and Analytics', 'location': [235, 26, 251, 220], 'label': 'None', 'tag': 'None'}, 'text_line8': {'value': 'SEO', 'location': [263, 26, 279, 45], 'label': 'None', 'tag': 'None'}, 'text_line9': {'value': 'Facebook/ Instagram/ Google Ads', 'location': [291, 26, 307, 196], 'label': 'None', 'tag': 'None'}, 'text_line10': {'value': 'Content Marketing', 'location': [319, 26, 335, 119], 'label': 'None', 'tag': 'None'}, 'text_line11': {'value': 'QUALITIES', 'location': [363, 25, 382, 116], 'label': 'None', 'tag': 'None'}, 'text_line12': {'value': 'Good at communicate in English, team work.', 'location': [397, 25, 413, 246], 'label': 'None', 'tag': 'None'}, 'text_line13': {'value': 'Hard working and being flexible.', 'location': [409, 25, 425, 183], 'label': 'None', 'tag': 'None'}, 'text_line14': {'value': 'Being dynamic, sociable, enthusiastic,', 'location': [421, 25, 437, 215], 'label': 'None', 'tag': 'None'}, 'text_line15': {'value': 'friendly and honest.', 'location': [433, 25, 449, 123], 'label': 'None', 'tag': 'None'}, 'text_line16': {'value': 'Integrating with the position quickly.', 'location': [445, 25, 461, 203], 'label': 'None', 'tag': 'None'}, 'text_line17': {'value': 'OBJECTIVE', 'location': [495, 25, 515, 121], 'label': 'None', 'tag': 'None'}, 'text_line18': {'value': 'Working in a professional environment to', 'location': [529, 25, 545, 231], 'label': 'None', 'tag': 'None'}, 'text_line19': {'value': 'have more experience in e-commerce and', 'location': [541, 25, 557, 243], 'label': 'None', 'tag': 'None'}, 'text_line20': {'value': 'develop my career path for a long term.', 'location': [553, 25, 569, 224], 'label': 'None', 'tag': 'None'}, 'text_line21': {'value': 'NEW OPPORTUNITIES COMPANY', 'location': [236, 260, 252, 467], 'label': 'None', 'tag': 'None'}, 'text_line22': {'value': '(March 2018-Now)', 'location': [250, 260, 263, 351], 'label': 'None', 'tag': 'None'}, 'text_line23': {'value': 'Digital Marketing', 'location': [274, 260, 291, 347], 'label': 'None', 'tag': 'None'}, 'text_line24': {'value': 'Manage web and member in Molo.vn.', 'location': [286, 260, 303, 444], 'label': 'None', 'tag': 'None'}, 'text_line25': {'value': 'Create, review and optimize Facebook, Instagram Ads.', 'location': [298, 260, 315, 524], 'label': 'None', 'tag': 'None'}, 'text_line26': {'value': 'Researching clients’ target/goals for each consumed products.', 'location': [310, 260, 327, 568], 'label': 'None', 'tag': 'None'}, 'text_line27': {'value': 'Build up, manage and SEO for websites.', 'location': [322, 260, 339, 451], 'label': 'None', 'tag': 'None'}, 'text_line28': {'value': 'Manage Content team for editing and writing all the topic.', 'location': [334, 260, 351, 543], 'label': 'None', 'tag': 'None'}, 'text_line29': {'value': 'Ability of researching keyword through tools.', 'location': [346, 260, 363, 476], 'label': 'None', 'tag': 'None'}, 'text_line30': {'value': '168 COMPANY', 'location': [370, 260, 386, 349], 'label': 'None', 'tag': 'None'}, 'text_line31': {'value': '(January 2017-March 2018)', 'location': [385, 260, 398, 393], 'label': 'None', 'tag': 'None'}, 'text_line32': {'value': 'Marketing - SEO Staff', 'location': [408, 260, 425, 366], 'label': 'None', 'tag': 'None'}, 'text_line33': {'value': 'Using Google Analytics and Google Webmaster to control the', 'location': [421, 260, 437, 562], 'label': 'None', 'tag': 'None'}, 'text_line34': {'value': 'traffics.', 'location': [433, 260, 449, 296], 'label': 'None', 'tag': 'None'}, 'text_line35': {'value': 'Familiar with CMS Administrator, CMS Kentico, WordPress...', 'location': [445, 260, 461, 541], 'label': 'None', 'tag': 'None'}, 'text_line36': {'value': 'Manage 2 official websites: startupoffice.vn, office168.vn and 13', 'location': [457, 260, 473, 566], 'label': 'None', 'tag': 'None'}, 'text_line37': {'value': 'other website.', 'location': [469, 260, 485, 329], 'label': 'None', 'tag': 'None'}, 'text_line38': {'value': 'Having ability for writing, update news in real estate, start-ups', 'location': [481, 260, 497, 563], 'label': 'None', 'tag': 'None'}, 'text_line39': {'value': "and company's product.", 'location': [493, 260, 509, 380], 'label': 'None', 'tag': 'None'}, 'text_line40': {'value': 'Having ability for editors to review and approve content,', 'location': [505, 260, 521, 536], 'label': 'None', 'tag': 'None'}, 'text_line41': {'value': 'picture prior to publication.', 'location': [517, 260, 533, 392], 'label': 'None', 'tag': 'None'}, 'text_line42': {'value': "Able to optimize content, picture under SEO style and other's", 'location': [529, 260, 545, 555], 'label': 'None', 'tag': 'None'}, 'text_line43': {'value': 'searching program.', 'location': [541, 260, 557, 358], 'label': 'None', 'tag': 'None'}, 'text_line44': {'value': 'QUANGCAOVAT.COM.AU', 'location': [565, 260, 581, 415], 'label': 'None', 'tag': 'None'}, 'text_line45': {'value': '(January 2016-March 2017)', 'location': [579, 260, 592, 393], 'label': 'None', 'tag': 'None'}, 'text_line46': {'value': 'Web content management', 'location': [602, 260, 620, 398], 'label': 'None', 'tag': 'None'}, 'text_line47': {'value': 'Seeding forum.', 'location': [615, 260, 631, 334], 'label': 'None', 'tag': 'None'}, 'text_line48': {'value': 'Translate and edit news from English into Vietnamese.', 'location': [627, 260, 643, 524], 'label': 'None', 'tag': 'None'}, 'text_line49': {'value': 'Post and manage news, Ads in WordPress...', 'location': [639, 260, 655, 469], 'label': 'None', 'tag': 'None'}, 'text_line50': {'value': 'Approve Ads in website.', 'location': [651, 260, 667, 376], 'label': 'None', 'tag': 'None'}, 'text_line51': {'value': 'Watch and report the bugs in website.', 'location': [663, 260, 679, 446], 'label': 'None', 'tag': 'None'}, 'text_line52': {'value': 'WORLD SUBTITLES VN', 'location': [687, 260, 703, 403], 'label': 'None', 'tag': 'None'}, 'text_line53': {'value': '(October 2016-March 2017)', 'location': [701, 260, 715, 393], 'label': 'None', 'tag': 'None'}, 'text_line54': {'value': 'English Subtitl', 'location': [725, 260, 742, 332], 'label': 'None', 'tag': 'None'}, 'text_line55': {'value': 'Translating from English to Vietnamese in various movies and', 'location': [737, 260, 754, 563], 'label': 'None', 'tag': 'None'}, 'text_line56': {'value': 'dramas such as: Moon Embracing the Sun (K-drama), The', 'location': [749, 260, 766, 544], 'label': 'None', 'tag': 'None'}, 'text_line57': {'value': 'Originals (US series)...', 'location': [761, 260, 778, 361], 'label': 'None', 'tag': 'None'}, 'text_line58': {'value': 'QC for movies and dramas has passed through the ingestion', 'location': [773, 260, 790, 562], 'label': 'None', 'tag': 'None'}, 'text_line59': {'value': 'process, there is one last check before it can use.', 'location': [785, 260, 802, 498], 'label': 'None', 'tag': 'None'}, 'name': 'other8.json'}
predicted = [{'name': 'tag_info', 'value': ['NGUYEN MAI PHUONG THY'], 'line': ['text_line0'], 'rect': [[43, 176, 66, 440]], 'graphcnn_confidence': [0.8935779]}, {'name': 'tag_edu', 'value': ['Digital Marketing', 'Octorber 26th 1993'], 'line': ['text_line1', 'text_line3'], 'rect': [[65, 174, 89, 292], [120, 202, 138, 293]], 'graphcnn_confidence': [0.73899, 0.81588525]}, {'name': 'tag_skill', 'value': ['SKILLS', 'QUALITIES', 'Good at communicate in English, team work.', 'Hard working and being flexible.', 'Integrating with the position quickly.'], 'line': ['text_line5', 'text_line11', 'text_line12', 'text_line13', 'text_line16'], 'rect': [[202, 26, 222, 85], [363, 25, 383, 117], [397, 25, 414, 247], [409, 25, 426, 184], [445, 25, 462, 204]], 'graphcnn_confidence': [0.9992585, 0.7811457, 0.88542295, 0.8153447, 0.36090693]}, {'name': 'tag_exp', 'value': ['WORK EXPERIENCE', 'Google Webmaster tools and Analytics', 'SEO', 'Facebook/ Instagram/ Google Ads', 'Content Marketing', 'Being dynamic, sociable, enthusiastic,', 'NEW OPPORTUNITIES COMPANY', '(March 2018-Now)', 'Digital Marketing', 'Manage web and member in Molo.vn.', 'Create, review and optimize Facebook, Instagram Ads.', 'Researching clients’ target/goals for each consumed products.', 'Build up, manage and SEO for websites.', 'Manage Content team for editing and writing all the topic.', 'Ability of researching keyword through tools.', '168 COMPANY', '(January 2017-March 2018)', 'Marketing - SEO Staff', 'Using Google Analytics and Google Webmaster to control the', 'traffics.', 'Familiar with CMS Administrator, CMS Kentico, WordPress...', 'Manage 2 official websites: startupoffice.vn, office168.vn and 13', 'other website.', 'Having ability for writing, update news in real estate, start-ups', "and company's product.", 'Having ability for editors to review and approve content,', 'picture prior to publication.', "Able to optimize content, picture under SEO style and other's", 'searching program.', 'QUANGCAOVAT.COM.AU', '(January 2016-March 2017)', 'Web content management', 'Seeding forum.', 'Translate and edit news from English into Vietnamese.', 'Post and manage news, Ads in WordPress...', 'Approve Ads in website.', 'Watch and report the bugs in website.', 'WORLD SUBTITLES VN', '(October 2016-March 2017)', 'English Subtitl', 'Translating from English to Vietnamese in various movies and', 'dramas such as: Moon Embracing the Sun (K-drama), The', 'Originals (US series)...', 'process, there is one last check before it can use.'], 'line': ['text_line6', 'text_line7', 'text_line8', 'text_line9', 'text_line10', 'text_line14', 'text_line21', 'text_line22', 'text_line23', 'text_line24', 'text_line25', 'text_line26', 'text_line27', 'text_line28', 'text_line29', 'text_line30', 'text_line31', 'text_line32', 'text_line33', 'text_line34', 'text_line35', 'text_line36', 'text_line37', 'text_line38', 'text_line39', 'text_line40', 'text_line41', 'text_line42', 'text_line43', 'text_line44', 'text_line45', 'text_line46', 'text_line47', 'text_line48', 'text_line49', 'text_line50', 'text_line51', 'text_line52', 'text_line53', 'text_line54', 'text_line55', 'text_line56', 'text_line57', 'text_line59'], 'rect': [[202, 260, 222, 408], [235, 26, 252, 221], [263, 26, 280, 46], [291, 26, 308, 197], [319, 26, 336, 120], [421, 25, 438, 216], [236, 260, 253, 468], [250, 260, 264, 352], [274, 260, 292, 348], [286, 260, 304, 445], [298, 260, 316, 525], [310, 260, 328, 569], [322, 260, 340, 452], [334, 260, 352, 544], [346, 260, 364, 477], [370, 260, 387, 350], [385, 260, 399, 394], [408, 260, 426, 367], [421, 260, 438, 563], [433, 260, 450, 297], [445, 260, 462, 542], [457, 260, 474, 567], [469, 260, 486, 330], [481, 260, 498, 564], [493, 260, 510, 381], [505, 260, 522, 537], [517, 260, 534, 393], [529, 260, 546, 556], [541, 260, 558, 359], [565, 260, 582, 416], [579, 260, 593, 394], [602, 260, 621, 399], [615, 260, 632, 335], [627, 260, 644, 525], [639, 260, 656, 470], [651, 260, 668, 377], [663, 260, 680, 447], [687, 260, 704, 404], [701, 260, 716, 394], [725, 260, 743, 333], [737, 260, 755, 564], [749, 260, 767, 545], [761, 260, 779, 362], [785, 260, 803, 499]], 'graphcnn_confidence': [0.99415123, 0.90705657, 0.61165524, 0.5477153, 0.91207606, 0.9360479, 0.9750347, 0.9902546, 0.99741143, 0.9994742, 0.9966475, 0.9925031, 0.9962364, 0.9890121, 0.99415493, 0.9027652, 0.98683244, 0.99125195, 0.9442009, 0.9973311, 0.9910488, 0.9923716, 0.98476, 0.951067, 0.9869773, 0.9588187, 0.75392944, 0.96356916, 0.9789124, 0.9584821, 0.9870423, 0.9797178, 0.96967024, 0.80526704, 0.9933393, 0.9785663, 0.9750415, 0.9760792, 0.9836191, 0.98990285, 0.9176805, 0.866612, 0.94547236, 0.5567665]}]

tag = rules(json_input, predicted)
for t in tag:
    print("+" * 10 + t + "+" * 10)
    for v in tag[t]:
        print(v[0])
'''