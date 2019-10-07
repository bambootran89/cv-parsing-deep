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
                x_mean = np.mean([i[1] for i in act_index_boxes + 3*[find_a_hook]])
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
            # if tag == "tag_info":
            #    buf = join_text(result[tag], is_sorted=True)
            # else:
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


json_input = dict(
    text_line0={'value': 'TRẦN NGỌC BẢO TRỌNG', 'location': [1455, 63, 1471, 295], 'label': 'None', 'tag': 'None'},
    text_line1={'value': '08/08/1996', 'location': [1508, 63, 1519, 166], 'label': 'None', 'tag': 'None'},
    text_line2={'value': 'baotrong258@gmail.com', 'location': [1508, 219, 1519, 348], 'label': 'None', 'tag': 'None'},
    text_line3={'value': '0967 125 075', 'location': [1532, 63, 1543, 153], 'label': 'None', 'tag': 'None'},
    text_line4={'value': '873/18 Le Duc Tho, Ward 16, Go Vap', 'location': [1532, 207, 1543, 465], 'label': 'None',
                'tag': 'None'},
    text_line5={'value': 'DFDFDGGDFGDFGDF District, HCMC', 'location': [1546, 78, 1557, 299], 'label': 'None',
                'tag': 'None'},
    text_line6={'value': 'KINH NGHIỆM LÀM VIỆC', 'location': [1595, 81, 1606, 242], 'label': 'None',
                'tag': 'None'},
    text_line7={'value': '09/2014', 'location': [1628, 67, 1639, 113], 'label': 'None', 'tag': 'None'},
    text_line8={'value': 'đến nay', 'location': [1647, 69, 1658, 110], 'label': 'None', 'tag': 'None'},
    text_line9={'value': '\uf0b7 Tiêm Vacxin gà (Cửa hàng bán thuốc)', 'location': [1621, 120, 1633, 333],
                'label': 'None', 'tag': 'None'},
    text_line10={'value': '\uf0b7 Tiêm Vacxin bò (Xã)', 'location': [1638, 120, 1649, 244], 'label': 'None',
                 'tag': 'None'},
    text_line11={'value': '\uf0b7 Tham gia Trạm xá Thú Y', 'location': [1655, 120, 1666, 270], 'label': 'None',
                 'tag': 'None'}, text_line12={
        'value': '\uf0b7 Thực tập trại heo 3 tháng, công việc cụ thể: kiểm thuốc, cám nhập vào, tính lượng',
        'location': [1671, 120, 1683, 544], 'label': 'None', 'tag': 'None'},
    text_line13={'value': 'cám cho 1 tuần, tính toán lượng vaccine, tiêm thuốc bệnh, tiêm vaccin',
                 'location': [1688, 134, 1699, 474], 'label': 'None', 'tag': 'None'}, text_line14={
        'value': '\uf0b7 Các công việc làm thêm khác: phục vụ bán cơm, nhân viên bảo vệ cho sự kiện, làm',
        'location': [1704, 120, 1715, 546], 'label': 'None', 'tag': 'None'},
    text_line15={'value': 'nhân viên tại quán photocopy, bán hoa ngày lễ..', 'location': [1720, 134, 1731, 367],
                 'label': 'None', 'tag': 'None'},
    text_line16={'value': 'HỌCVẤN', 'location': [1762, 63, 1773, 145], 'label': 'None', 'tag': 'None'},
    text_line17={'value': '2014-2019', 'location': [1790, 57, 1801, 110], 'label': 'None', 'tag': 'None'},
    text_line18={'value': '\uf0b7 Ngành Bác Sỹ Thú Y', 'location': [1788, 116, 1800, 268], 'label': 'None',
                 'tag': 'None'},
    text_line19={'value': 'Trường Đại Học Tây Nguyên', 'location': [1805, 134, 1816, 279], 'label': 'None',
                 'tag': 'None'}, text_line20={
        'value': 'Thành tích: Liên tiếp nhận được học bổng tại Trường trong quá trình theo học.',
        'location': [1821, 134, 1831, 520], 'label': 'None', 'tag': 'None'},
    text_line21={'value': '2018', 'location': [1838, 78, 1848, 104], 'label': 'None', 'tag': 'None'},
    text_line22={'value': '\uf0b7 Tiếng Anh B1', 'location': [1837, 116, 1848, 206], 'label': 'None', 'tag': 'None'},
    text_line23={'value': 'CÁC HOẠT ĐỘNG NGOẠI KHÓA', 'location': [1890, 85, 1901, 274], 'label': 'None',
                 'tag': 'None'},
    text_line24={'value': '2015', 'location': [1924, 84, 1934, 110], 'label': 'None', 'tag': 'None'},
    text_line25={'value': '\uf0b7 Hiến máu nhân đạo', 'location': [1922, 116, 1933, 231], 'label': 'None',
                 'tag': 'None'},
    text_line26={'value': '2018', 'location': [1950, 84, 1960, 110], 'label': 'None', 'tag': 'None'},
    text_line27={'value': '\uf0b7 Dạy học tình nguyện', 'location': [1949, 116, 1961, 236], 'label': 'None',
                 'tag': 'None'},
    text_line28={'value': 'KỸNĂNG', 'location': [1991, 63, 2002, 144], 'label': 'None', 'tag': 'None'},
    text_line29={'value': 'Ngoại Ngữ:', 'location': [2016, 85, 2027, 146], 'label': 'None', 'tag': 'None'},
    text_line30={'value': 'Tiếng Anh', 'location': [2032, 85, 2043, 139], 'label': 'None', 'tag': 'None'},
    text_line31={'value': 'Vi Tính:', 'location': [2048, 85, 2059, 131], 'label': 'None', 'tag': 'None'},
    text_line32={'value': 'Excel, Word, PP', 'location': [2064, 85, 2075, 174], 'label': 'None', 'tag': 'None'},
    text_line33={'value': 'Đánh máy', 'location': [2080, 85, 2091, 137], 'label': 'None', 'tag': 'None'},
    text_line34={'value': 'Kỹ Năng Khác:', 'location': [2016, 347, 2027, 430], 'label': 'None', 'tag': 'None'},
    text_line35={'value': 'Chuyên môn', 'location': [2032, 347, 2043, 412], 'label': 'None', 'tag': 'None'},
    text_line36={'value': 'Giao tiếp', 'location': [2048, 347, 2059, 394], 'label': 'None', 'tag': 'None'},
    text_line37={'value': 'Thích nghi môi trường mới', 'location': [2064, 347, 2075, 481], 'label': 'None',
                 'tag': 'None'},
    text_line38={'value': 'Chịu áp lực cao', 'location': [2080, 347, 2091, 426], 'label': 'None', 'tag': 'None'},
    text_line39={
        'value': 'MỤC TIÊU NGHỀ NGHIỆP: Mong muốn được làm việc trong môi trường chuyên nghiệp để',
        'location': [3548, 63, 3559, 548], 'label': 'None', 'tag': 'None'}, text_line40={
        'value': 'phát huy và phát triển được các kỹ năng và năng lực của bản thân. Mang lại nhiều giá trị cho Công',
        'location': [3564, 63, 3575, 540], 'label': 'None', 'tag': 'None'}, text_line41={
        'value': 'Ty, xây dựng thương hiệu bản thân tốt trên thị trường và gia tăng thu nhập cá nhân.',
        'location': [3580, 63, 3591, 467], 'label': 'None', 'tag': 'None'}, name='other21.json')

predicted = [{'name': 'tag_info', 'value': ['TRẦN NGỌC BẢO TRỌNG', '08/08/1996', 'baotrong258@gmail.com', '0967 125 075', '873/18 Le Duc Tho, Ward 16, Go Vap', 'DFDFDGGDFGDFGDF District, HCMC'], 'line': ['text_line0', 'text_line1', 'text_line2', 'text_line3', 'text_line4', 'text_line5'], 'rect': [[1455, 63, 1472, 296], [1508, 63, 1520, 167], [1508, 219, 1520, 349], [1532, 63, 1544, 154], [1532, 207, 1544, 466], [1546, 78, 1558, 300]], 'graphcnn_confidence': [0.6284701, 0.9711971, 0.9366486, 0.9680653, 0.94644284, 0.6799915]}, {'name': 'tag_exp', 'value': ['KINH NGHIỆM LÀM VIỆC', '09/2014', 'đến nay', '\uf0b7 Tiêm Vacxin gà (Cửa hàng bán thuốc)', '\uf0b7 Tiêm Vacxin bò (Xã)', '\uf0b7 Tham gia Trạm xá Thú Y', '\uf0b7 Thực tập trại heo 3 tháng, công việc cụ thể: kiểm thuốc, cám nhập vào, tính lượng', 'cám cho 1 tuần, tính toán lượng vaccine, tiêm thuốc bệnh, tiêm vaccin', '\uf0b7 Các công việc làm thêm khác: phục vụ bán cơm, nhân viên bảo vệ cho sự kiện, làm', 'nhân viên tại quán photocopy, bán hoa ngày lễ..', 'Ty, xây dựng thương hiệu bản thân tốt trên thị trường và gia tăng thu nhập cá nhân.'], 'line': ['text_line6', 'text_line7', 'text_line8', 'text_line9', 'text_line10', 'text_line11', 'text_line12', 'text_line13', 'text_line14', 'text_line15', 'text_line41'], 'rect': [[1595, 81, 1607, 243], [1628, 67, 1640, 114], [1647, 69, 1659, 111], [1621, 120, 1634, 334], [1638, 120, 1650, 245], [1655, 120, 1667, 271], [1671, 120, 1684, 545], [1688, 134, 1700, 475], [1704, 120, 1716, 547], [1720, 134, 1732, 368], [3580, 63, 3592, 468]], 'graphcnn_confidence': [0.9732785, 0.89365304, 0.60373473, 0.969146, 0.9440806, 0.9315442, 0.9518077, 0.9477344, 0.9548044, 0.9365143, 0.4765662]}, {'name': 'tag_edu', 'value': ['\uf0b7 Ngành Bác Sỹ Thú Y', 'Trường Đại Học Tây Nguyên'], 'line': ['text_line18', 'text_line19'], 'rect': [[1788, 116, 1801, 269], [1805, 134, 1817, 280]], 'graphcnn_confidence': [0.59389246, 0.66467154]}, {'name': 'tag_skill', 'value': ['KỸNĂNG', 'Ngoại Ngữ:', 'Tiếng Anh', 'Vi Tính:', 'Excel, Word, PP', 'Kỹ Năng Khác:', 'Chuyên môn', 'Giao tiếp', 'Thích nghi môi trường mới'], 'line': ['text_line28', 'text_line29', 'text_line30', 'text_line31', 'text_line32', 'text_line34', 'text_line35', 'text_line36', 'text_line37'], 'rect': [[1991, 63, 2003, 145], [2016, 85, 2028, 147], [2032, 85, 2044, 140], [2048, 85, 2060, 132], [2064, 85, 2076, 175], [2016, 347, 2028, 431], [2032, 347, 2044, 413], [2048, 347, 2060, 395], [2064, 347, 2076, 482]], 'graphcnn_confidence': [0.49205086, 0.44741654, 0.8782036, 0.829358, 0.46377409, 0.9600154, 0.92526734, 0.9830534, 0.9187437]}]

tag = rules(json_input, predicted)
for t in tag:
    print("+" * 10 + t + "+" * 10)
    for v in tag[t]:
        print(v[0])

