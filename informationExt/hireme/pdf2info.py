#!/usr/bin/env python
# coding: utf-8
__author__ = 'bamboo'
from hireme.preprocessing_data.textline_converter import get_textline
from hireme.rules import rules
from hireme.ocr_layout import pdftotext_converter, pdftohtml_converter
OFFSET_SIZE = 17


# running on linux server (cloud)
def cv2json(inputfile):
    pages, p_size = pdftohtml_converter(inputfile)

    output = {}
    page_size = {}
    for i in range(len(pages)):
        output["page_%d" % i] = pages[i]
        page_size["page_%d" % i] = p_size[i]

    offset = 0
    count = 0
    result = {}
    for p in output:
        result, offset, count, _ = get_textline(output[p], page_size[p], result, offset, count)

    result['name'] = inputfile.replace(".pdf", '.json').split("/")[-1]
    if len(result) <= 1:
        return {"type":1, "name":"can not parse your cv"}, result
    else:
        return {"type":-1, "name": "uploading to deep model"}, result


# running on power server (local)
def json2info(en_graph_model, vn_graph_model, result):
    en_input_data, en_num_unknown_words = en_graph_model.feed_data(result)
    vn_input_data, vn_num_unknown_words = vn_graph_model.feed_data(result)
    if vn_num_unknown_words < en_num_unknown_words:
        print("select vietnamese model", vn_num_unknown_words, en_num_unknown_words)
        vn_tag = vn_graph_model.predict(vn_input_data)
        vn = rules(result, vn_tag)
        vn['type'] = 'vn'
        if len(vn) < 5:
            print("select english model", vn_num_unknown_words, en_num_unknown_words)
            en_tag = en_graph_model.predict(en_input_data)
            en = rules(result, en_tag)
            en['type'] = 'en'
            if len(en) > len(vn):
                return en
        return vn
    else:
        print("select english model", vn_num_unknown_words, en_num_unknown_words)
        en_tag = en_graph_model.predict(en_input_data)
        en = rules(result, en_tag)
        en['type'] = 'en'
        if len(en) < 5:
            print("select vietnamese model", vn_num_unknown_words, en_num_unknown_words)
            vn_tag = vn_graph_model.predict(vn_input_data)
            vn = rules(result, vn_tag)
            vn['type'] = 'vn'
            if len(vn) > len(en):
                return vn
        return en


def pdf2json(en_graph_model, vn_graph_model, inputfile):
    """
    :param inputfile:
    :return:
    """
    err, r = cv2json(inputfile)
    if err['type']>0:
        print("+"*10, err['name'], "+"*10)
        return []
    else:
        print("+"*10, err['name'], "+"*10)
        return json2info(en_graph_model, vn_graph_model, r)