#!/usr/bin/env python
# coding: utf-8

import os
import xml.etree.ElementTree as ET
from graphcnn.preprocessing_data.textline_converter import get_textline
from graphcnn.inference import GraphCnnModel
from rules import rules


def charactor_level_parsing(tree):
    state = -1
    pre_state = -1
    # 0 for page, 1 for textbox, 2 for textline, 3 for text
    page = []
    textbox = []
    textline = []
    text = []
    text_location = []

    for elem in tree.iter():
        if elem.tag == 'text':
            pre_state = state
            state = 3
            if elem.text is not None:
                text.append(elem.text)
                if len(elem.attrib) > 0:
                    text_location.append(elem.attrib['bbox'])

        if elem.tag == 'textline':
            pre_state = state
            state = 2
            if pre_state > state:
                textline.append([line_location, "".join(text)])
                text = []
            line_location = elem.attrib['bbox']
        if elem.tag == 'textbox':
            pre_state = state
            state = 1
            if pre_state > state:
                textline.append([line_location, "".join(text)])
                textbox.append([box_location, textline])
                textline = []
                text = []
            box_location = elem.attrib['bbox']
        if elem.tag == 'page':
            pre_state = state
            state = 0
            if pre_state > state:
                if len(textbox)>0:
                    page.append(textbox)

                if len(textbox) == 0 and len(text_location) > 0:
                    per_line_dict = {}
                    for i in range(len(text_location)):
                        cur_y = float(text_location[i].split(",")[-1])
                        per_line_dict[cur_y] = per_line_dict.get(cur_y,[]) + [i]

                    for key in per_line_dict:
                        try:
                            textline = "".join([text[i] for i in per_line_dict[key]])
                        except:
                            continue
                        firstbox = text_location[per_line_dict[key][0]].split(",")
                        lastbox = text_location[per_line_dict[key][-1]].split(",")
                        box_location = ",".join(firstbox[:2]+lastbox[-2:])
                        textbox.append([box_location, textline])

                    if len(textbox) > 0:
                        page.append(textbox)

                textbox = []
                textline = []
                text = []
                pre_state = -1

    if len(textbox) > 0:
        page.append(textbox)

    if len(textbox) == 0 and len(text_location) > 0:
        per_line_dict = {}
        for i in range(len(text_location)):
            cur_y = float(text_location[i].split(",")[-1])
            per_line_dict[cur_y] = per_line_dict.get(cur_y, []) + [i]

        for key in per_line_dict:
            try:
                textline = "".join([text[i] for i in per_line_dict[key]])
            except:
                continue
            firstbox = text_location[per_line_dict[key][0]].split(",")
            lastbox = text_location[per_line_dict[key][-1]].split(",")
            box_location = ",".join(firstbox[:2] + lastbox[-2:])
            textbox.append([box_location, textline])

        if len(textbox) > 0:
            page.append(textbox)
    return page


def pdf2json(graph_model, inputfile):
    """
    :param inputfile:
    :return:
    """
    cmd = "pdf2txt.py -S -o '%s' '%s'" % (inputfile.replace(".pdf", '.xml'), inputfile)

    os.system(cmd)

    with open(inputfile.replace(".pdf", '.xml')) as f:
        original_response = f.read()
    os.remove(inputfile.replace(".pdf", '.xml'))

    fixed = original_response.replace('', '')
    tree = ET.fromstring(fixed, ET.XMLParser(encoding='utf-8'))
    pages = charactor_level_parsing(tree)

    output = {}
    for i in range(len(pages)):
        output["page_%d" % i] = pages[i]

    offset = 0
    count = 0
    result = {}
    for p in output:
        result, offset, count, _, _ = get_textline(output[p], result, offset, count)

    result['name'] = inputfile.replace(".pdf",'.json').split("/")[-1]
    if len(result)<=1:
        return []

    for i in range(1):
        tag = graph_model.predict(result)

    return rules(result, tag)


if __name__ == '__main__':

    graph_model = GraphCnnModel(default_en_embedding_path = "embedding/GoogleNews-vectors-negative300.bin",\
                            default_vn_embedding_path = "embedding/baomoi.window2.vn.model.bin", \
                            default_unknown_address = "embedding/unknown_address.npy", \
                            default_unknown_exp = "embedding/unknown_exp.npy", \
                            default_unknown_skill = "embedding/unknown_skill.npy",\
                            default_model_path = "output/export/best_value_exporter",
                            default_class_path = "informationExt/graphcnn/data/en_classes_sum.json"
                           )
    tag = pdf2json(graph_model,"./not_labeled/CV_1565054802.pdf")
    print("tag", tag)
    print("-" * 200)