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
from pyresparser import ResumeParser
import pandas as pd
from hireme.accent_vietnamese import counting_accents
from hireme.validation import date_parsing
from functools import reduce
from datetime import datetime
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
        return {"type": 1, "name": "can not parse your cv"}, result
    else:
        return {"type": -1, "name": "uploading to deep model"}, result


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
                try:
                    tag['extractor']['info'] = en_get_info_slot(en_info[0], tag[t], en_info[1])
                except:
                    pass
            elif t == 'tag_edu':
                try:
                    tag['extractor']['edu'] = en_get_edu_block(en_edu[0], tag[t], en_edu[1])
                except:
                    pass
            elif t == 'tag_exp':
                try:
                    tag['extractor']['exp'] = en_get_exp_block(en_exp[0], tag[t], en_exp[1])
                except:
                    pass

    return tag


# running on power server (local)
def json2info(graph_model, info_model, edu_model, exp_model, result, threshold=10):
    en_graph_model, vn_graph_model = graph_model
    en_input_data, en_num_unknown_words = en_graph_model.feed_data(result)
    vn_input_data, vn_num_unknown_words = vn_graph_model.feed_data(result)
    sum_text = " ".join([result[k]['value'] for k in result if k != 'name'])

    if vn_num_unknown_words < en_num_unknown_words or counting_accents(sum_text) > threshold:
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


def api_extractor(raw_predicted, r):
    if (raw_predicted.get('name') is None and r['extractor'].get("info", dict()).get(
            'name') is not None) or \
            (raw_predicted.get('name') is not None and r['extractor'].get("info", dict()).get(
                'name') is not None):

        for i in range(len(r['extractor'].get("info", dict()).get('name', []))):
            is_pass = True
            for key in ['application', 'mobile', 'developer', 'computer', 'VIATE', 'Association',
                        'CURRICULUM']:
                if key.lower() in r['extractor'].get("info", dict()).get('name')[i].lower():
                    is_pass = False
                    break
            if is_pass:
                raw_predicted['name'] = r['extractor'].get("info", dict()).get('name')[i]

            break

    if (raw_predicted.get('mobile_number') is None and r['extractor'].get("info", dict()).get(
            'phone') is not None) or \
            (raw_predicted.get('mobile_number') is not None and r['extractor'].get("info",
                                                                                   dict()).get(
                'phone') is not None):
        for p in r['extractor'].get("info", dict()).get('phone', []):
            if len(p) > 4 and len(p) > len(raw_predicted.get('phone', "")):
                raw_predicted['mobile_number'] = p

    if (raw_predicted.get('email') is None and r['extractor'].get("info", dict()).get(
            'email') is not None) or \
            (raw_predicted.get('email') is not None and r['extractor'].get("info", dict()).get(
                'email') is not None):

        for p in r['extractor'].get("info", dict()).get('email', []):
            if len(p) > len(raw_predicted.get('email', "")):
                raw_predicted['email'] = p

    if raw_predicted['college_name'] is None:
        raw_predicted['college_name'] = []
    if raw_predicted['degree'] is None:
        raw_predicted['degree'] = []

    # edu
    for edu in r['extractor'].get("edu", []):
        raw_predicted['college_name'] += edu.get("school", [])
        i = 0
        for item in edu.get("degree", []):
            try:
                raw_predicted['degree'].append("%s in %s" % (item, edu.get("major", [])[i]))
            except:
                raw_predicted['degree'].append("%s" % item)
            i += 1
    # exp
    skills = []
    years = []
    details = []
    if raw_predicted['experience'] is None:
        raw_predicted['experience'] = []
    if raw_predicted['designation'] is None:
        raw_predicted['designation'] = []
    if raw_predicted['company_names'] is None:
        raw_predicted['company_names'] = []
    if raw_predicted['skills'] is None:
        raw_predicted['skills'] = []

    for exp in r['extractor'].get("exp", []):
        raw_predicted['designation'] += exp.get("title", [])
        raw_predicted['company_names'] += exp.get("campany", [])
        skills += exp.get("skill", [])
        years += exp.get("year", [])
        details += exp.get("detail", [])

    details_str = [d for d in details if isinstance(d, str)]
    details_list = [d for d in details if isinstance(d, tuple)]
    details = details_str
    for d in details_list:
        details += d

    raw_predicted['experience'] += details
    raw_predicted['skills'] += skills

    for item in raw_predicted['experience']:
        try:
            l = date_parsing(item)
            years += l
        except:
            pass
    years = [item.split("-") for item in years]

    if len(years) > 0:
        ys = []
        for i in reduce(lambda x, y: x + y, years):
            try:
                ys.append(pd.to_datetime(i))
            except:
                pass
        min_year = min(ys)
        max_year = datetime.now()
        delta = (max_year - min_year).days / 365.2425
        if raw_predicted['total_experience'] < delta:
            raw_predicted['total_experience'] = delta

    raw_predicted['experience'] = list(set(raw_predicted['experience']))
    raw_predicted['skills'] = list(set(raw_predicted['skills']))
    return raw_predicted


def pdf2json(graph_model, info_model, edu_model, exp_model, inputfile):
    """
    :param inputfile:
    :return:
    """

    err, r = cv2json(inputfile)
    if err['type'] > 0:
        print("+" * 10, err['name'], "+" * 10)
        return dict()
    else:
        print("+" * 10, err['name'], "+" * 10)
        r = json2info(graph_model, info_model, edu_model, exp_model, r)
        if r['type'] == 'en':
            raw_predicted = ResumeParser(inputfile).get_extracted_data()
            r['requested_format'] = api_extractor(raw_predicted, r)
        return r
