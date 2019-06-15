#!/usr/bin/env python
# coding: utf-8

import os
import xml.etree.ElementTree as ET
from graphcnn.preprocessing_data.sum_data import get_textline
from graphcnn.inference import GraphCnnModel

def charactor_level_parsing(tree):
    state = -1
    pre_state = -1
    # 0 for page, 1 for textbox, 2 for textline, 3 for text
    page = []
    textbox = []
    textline = []
    text = []

    for elem in tree.iter():
        if elem.tag == 'text':
            pre_state = state
            state = 3
            if elem.text is not None:
                text.append(elem.text)
        if elem.tag == 'textline':
            pre_state = state
            state = 2
            if pre_state > state:
                textline.append((line_location, "".join(text)))
                text = []
            line_location = elem.attrib['bbox']
        if elem.tag == 'textbox':
            pre_state = state
            state = 1
            if pre_state > state:
                textline.append((line_location, "".join(text)))
                textbox.append((box_location, textline))
                textline = []
                text = []
            box_location = elem.attrib['bbox']
        if elem.tag == 'page':

            pre_state = state
            state = 0
            if pre_state > state:
                page.append(textbox)
                textbox = []
                textline = []
                text = []
                pre_state = -1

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
        result, offset, count, _ = get_textline(output[p], result, offset, count)

    result['name'] = inputfile.replace(".pdf",'.json').split("/")[-1]

    for i in range(1):
        key, value = graph_model.predict(result)

    return key, value

if __name__ == '__main__':

    graph_model = GraphCnnModel()
    key, value = pdf2json(graph_model,"./cv_sample/cv-anhdv-backend_20190520_113953585.pdf")
    print("key", key)
    print("-" * 200)
    print("value", value)



