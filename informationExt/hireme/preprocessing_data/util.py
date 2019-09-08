__author__ = 'bamboo'
import cv2


def overlap_element(pred, ele):
    xA = max(pred[0], ele[0])
    yA = max(pred[1], ele[1])
    xB = min(pred[2], ele[2])
    yB = min(pred[3], ele[3])

    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

    pred_locArea = (pred[2] - pred[0] + 1) * (pred[3] - pred[1] + 1)
    gt_locArea = (ele[2] - ele[0] + 1) * (ele[3] - ele[1] + 1)

    iou = interArea / float(pred_locArea + gt_locArea - interArea)

    return iou


def check_align(pred, gt):
    return abs(pred[1] - gt[1]) <= 20


def _overlap(pred, list_loc):
    ious = []
    idxs = []
    for idx, ele in enumerate(list_loc):
        iou = overlap_element(pred, ele)
        if iou > 0.0001 and check_align(pred, ele):
            ious.append(iou)
            idxs.append(idx)
    return ious, idxs


def overlap_ratio(pred, target):
    ratio, idx = _overlap(pred, target)
    return ratio, idx


def draw_label_with_key(regions, img, main_key):
    target_loc = []
    target_label = []
    target_fm_key = []
    target_type_key = []
    target_checkbox = []

    for region in regions:
        if 'x' not in region['shape_attributes']:
            continue
        # if region['region_attributes']['formal_key'].strip() not in main_key:
        #     continue
        x = region['shape_attributes']['x']
        y = region['shape_attributes']['y']
        width = region['shape_attributes']['width']
        height = region['shape_attributes']['height']
        try:
            key_type = region['region_attributes']['type']
        except:
            key_type = region['region_attributes']['key_type']
        if key_type not in ['key', 'value', 'common', 'master']:
            continue
        if key_type == 'value':
            color = (255, 0, 0)
        else:
            color = (0, 255, 0)
        target_loc.append([x, y, x + width, y + height])
        target_label.append(region['region_attributes']['label'])
        target_type_key.append(key_type)
        try:
            target_fm_key.append(region['region_attributes']['formal_key'].strip())
        except:
            target_fm_key.append(region['region_attributes']['key'].strip())
        try:
            target_checkbox.append(region['region_attributes']['text_category'] == 'checkbox')
        except:
            target_checkbox.append(region['region_attributes']['category'] == 'checkbox')
        img = cv2.rectangle(img, (x, y), (x + width, y + height), color, 5)
    return img, target_loc, target_label, target_fm_key, target_type_key, target_checkbox


def draw_label_wo_key(regions, img):
    target_loc = []
    target_label = []
    target_fm_key = []

    for region in regions:
        if 'x' not in region['shape_attributes']:
            continue
        x = region['shape_attributes']['x']
        y = region['shape_attributes']['y']
        width = region['shape_attributes']['width']
        height = region['shape_attributes']['height']
        if region['region_attributes']['type'] not in ['key', 'value']:
            continue
        if region['region_attributes']['type'] == 'key':
            color = (255, 0, 0)
        elif region['region_attributes']['type'] == 'value':
            color = (0, 255, 0)
        target_loc.append([x, y, x + width, y + height])
        target_label.append(region['region_attributes']['label'])
        target_fm_key.append(region['region_attributes']['formal_key'].strip())
        img = cv2.rectangle(img, (x, y), (x + width, y + height), color, 5)
    return img, target_loc, target_label, target_fm_key
