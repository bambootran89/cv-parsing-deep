#!/usr/bin/env python
# coding: utf-8
__author__ = 'bamboo'
import os
import xml.etree.ElementTree as ET
from graphcnn.preprocessing_data.textline_converter import get_textline
from graphcnn.inference import GraphCnnModel
from rules import rules
from graphcnn.config import VnConfig, EnConfig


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


def pdf2json(en_graph_model, vn_graph_model ,inputfile):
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

    en_input_data, en_num_unknown_words = en_graph_model.feed_data(result)
    vn_input_data, vn_num_unknown_words = vn_graph_model.feed_data(result)
    if vn_num_unknown_words<en_num_unknown_words:
        print("select vietnamese model", vn_num_unknown_words, en_num_unknown_words)
        vn_tag = vn_graph_model.predict(vn_input_data)
        return rules(result, vn_tag)
    else:
        print("select english model", vn_num_unknown_words, en_num_unknown_words)
        en_tag = en_graph_model.predict(en_input_data)
        return rules(result, en_tag)



if __name__ == '__main__':

    en_graph_model = GraphCnnModel(default_en_embedding_path = "embedding/GoogleNews-vectors-negative300.bin",\
                            default_vn_embedding_path = "embedding/baomoi.window2.vn.model.bin", \
                            default_model_path = "en_output/export/best_value_exporter",
                            default_class_path = "informationExt/graphcnn/data/en_classes_sum.json",
                            config=EnConfig()
                           )
    vn_graph_model = GraphCnnModel(default_en_embedding_path="embedding/GoogleNews-vectors-negative300.bin", \
                                   default_vn_embedding_path="embedding/baomoi.window2.vn.model.bin", \
                                   default_model_path="vn_output/export/best_value_exporter",
                                   default_class_path="informationExt/graphcnn/data/vn_classes_sum.json",
                                   config=VnConfig()
                                   )

    tag = pdf2json(en_graph_model, vn_graph_model ,"./not_labeled/A10.pdf")
    print("tag", tag)
    print("-" * 200)