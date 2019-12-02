#!/usr/bin/env python
# coding: utf-8
__author__ = 'bamboo'
from hireme.preprocessing_data.textline_converter import get_textline
from hireme.rules import rules
from hireme.ocr_layout import pdftotext_converter, pdftohtml_converter
from hireme.en_extractors.info.enhance_predict import en_get_info_slot
from hireme.en_extractors.edu.enhance_predict import en_get_edu_block
from hireme.en_extractors.exp.enhance_predict import en_get_exp_block
from hireme.vn_extractors.info.enhance_predict import vn_get_info_slot
from hireme.vn_extractors.edu.enhance_predict import vn_get_edu_block
from hireme.vn_extractors.exp.enhance_predict import vn_get_exp_block

from hireme.accent_vietnamese import counting_accents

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


def extractor(tag, info_model, edu_model, exp_model):
    en_info, vn_info = info_model
    en_edu, vn_edu = edu_model
    en_exp, vn_exp = exp_model

    tag['extractor'] = {}

    if tag['type'] == 'vn':
        for t in tag:
            if len(tag[t]) == 0:
                continue
            if t == 'tag_info':
                try:
                    tag['extractor']['info'] = vn_get_info_slot(vn_info[0], tag[t], vn_info[1])
                except:
                    pass
            elif t == 'tag_edu':
                try:
                    tag['extractor']['edu'] = vn_get_edu_block(vn_edu[0], tag[t], vn_edu[1])
                except:
                    pass

            elif t == 'tag_exp':
                try:
                    tag['extractor']['exp'] = vn_get_exp_block(vn_exp[0], tag[t], vn_exp[1])
                except:
                    pass
    else:
        for t in tag:
            if len(tag[t]) == 0:
                continue
            if t == 'tag_info':
                tag['extractor']['info'] = en_get_info_slot(en_info[0], tag[t], en_info[1])
            elif t == 'tag_edu':
                tag['extractor']['edu'] = en_get_edu_block(en_edu[0], tag[t], en_edu[1])
            elif t == 'tag_exp':
                tag['extractor']['exp'] = en_get_exp_block(en_exp[0], tag[t], en_exp[1])

    return tag


# running on power server (local)
def json2info(graph_model, info_model, edu_model, exp_model, result, threshold=10):
    en_graph_model, vn_graph_model = graph_model
    en_input_data, en_num_unknown_words = en_graph_model.feed_data(result)
    vn_input_data, vn_num_unknown_words = vn_graph_model.feed_data(result)
    sum_text = " ".join([result[k]['value'] for k in result if k!='name'])

    if vn_num_unknown_words < en_num_unknown_words or counting_accents(sum_text)> threshold:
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
                return extractor(en, info_model, edu_model, exp_model)
        return extractor(vn, info_model, edu_model, exp_model)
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
                return extractor(vn, info_model, edu_model, exp_model)
        return extractor(en, info_model, edu_model, exp_model)


def pdf2json(graph_model, info_model, edu_model, exp_model, inputfile):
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
        return json2info(graph_model, info_model, edu_model, exp_model, r)