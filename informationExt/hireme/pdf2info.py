#!/usr/bin/env python
# coding: utf-8
__author__ = 'bamboo'
import os
import xml.etree.ElementTree as ET
from hireme.preprocessing_data.textline_converter import get_textline
from hireme.rules import rules
from gensim.parsing.preprocessing import strip_multiple_whitespaces
import numpy as np
import re
import copy
from pdfrw import PdfReader
import subprocess
from bs4 import BeautifulSoup

OFFSET_SIZE = 17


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
                join_text = strip_multiple_whitespaces(re.sub("\t", " ", "".join(text)))
                if np.mean([len(i) for i in join_text.split(" ")]) < 2:
                    join_text = []
                    b_text = list(re.sub("\t", " ", "".join(text).strip()))
                    if len(b_text) > 0:
                        for i in range(len(b_text)):
                            if i + 1 < len(b_text) and ((b_text[i + 1] != " " and b_text[i] != " ") or (
                                    b_text[i + 1] == " " and b_text[i] != " ") or (
                                                                b_text[i] == " " and b_text[i + 1] == " ")):
                                join_text.append(b_text[i])
                        join_text.append(b_text[-1])
                    join_text = "".join(join_text) + "\n"
                else:
                    join_text = re.sub("\t", " ", "".join(text))

                textline.append([line_location, join_text])
                text = []
            line_location = elem.attrib['bbox']
        if elem.tag == 'textbox':
            pre_state = state
            state = 1
            if pre_state > state:
                join_text = strip_multiple_whitespaces(re.sub("\t", " ", "".join(text)))
                if np.mean([len(i) for i in join_text.split(" ")]) < 2:
                    join_text = []
                    b_text = list(re.sub("\t", " ", "".join(text).strip()))
                    if len(b_text) > 0:
                        for i in range(len(b_text)):
                            if i + 1 < len(b_text) and ((b_text[i + 1] != " " and b_text[i] != " ") or (
                                    b_text[i + 1] == " " and b_text[i] != " ") or (
                                                                b_text[i] == " " and b_text[i + 1] == " ")):
                                join_text.append(b_text[i])
                        join_text.append(b_text[-1])
                    join_text = "".join(join_text) + "\n"
                else:
                    join_text = re.sub("\t", " ", "".join(text))

                textline.append([line_location, join_text])
                textl = copy.deepcopy(textline)
                if len(textl) > 100 and np.mean(
                        [len(i) for i in textl if isinstance(i, list) and isinstance(i[-1], str)]) < 3:
                    try:
                        textline = []
                        buf_textl = []
                        for here in textl:
                            if not isinstance(here, list) or not isinstance(here[-1], str):
                                continue
                            if len(buf_textl) == 0:
                                buf_textl.append(here)
                            else:
                                pre = buf_textl[-1]
                                px1, py1, px2, py2 = [float(i) for i in pre[0].split(",")]
                                x1, y1, x2, y2 = [float(i) for i in here[0].split(",")]
                                if py1 == y1 and y2 == py2:
                                    buf_textl.append(here)
                                else:
                                    if len(buf_textl) == 1:
                                        textline.append(buf_textl[0])
                                    else:
                                        merge = "".join([t[1][0] for t in buf_textl])
                                        last = buf_textl[-1]
                                        first = buf_textl[0]
                                        lx1, ly1, lx2, ly2 = [float(i) for i in last[0].split(",")]
                                        fx1, fy1, fx2, fy2 = [float(i) for i in first[0].split(",")]
                                        offset = 0
                                        if fy1 == ly2:
                                            offset = OFFSET_SIZE
                                        loc = ",".join([str(fx1), str(fy1), str(lx2), str(ly2 + offset)])
                                        textline.append([loc, re.sub("\t|\n", " ", merge)])
                                    buf_textl = [here]
                    except:
                        # revert to original textline
                        textline = textl

                textbox.append([box_location, textline])
                textline = []
                text = []
            box_location = elem.attrib['bbox']
        if elem.tag == 'page':
            pre_state = state
            state = 0
            if pre_state > state:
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
                        textbox.append([box_location, re.sub("\t", " ", textline)])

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
            textbox.append([box_location, re.sub("\t", " ", textline)])

        if len(textbox) > 0:
            page.append(textbox)
    return page


def pdfconvertor(inputfile):

    def check_version(pdf):
        subpro = subprocess.Popen(['pdfinfo', pdf],
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
        stdout, stderr = subpro.communicate()
        ver = 1.5

        for line in stdout.splitlines():
            if 'version' in str(line):
                rever = re.findall("[-+]?[0-9]+\.?[0-9]*", str(line))
                if len(rever)>0:
                    ver=float(rever[-1])
        return ver

    ver = check_version(inputfile)
    if ver>=1.7:

        cmd = "pdf2txt.py -S -o '%s' '%s'" % (inputfile.replace(".pdf", '.xml'), inputfile)

        os.system(cmd)

        with open(inputfile.replace(".pdf", '.xml')) as f:
            original_response = f.read()
        os.remove(inputfile.replace(".pdf", '.xml'))

        fixed = original_response.replace('', '')
        tree = ET.fromstring(fixed, ET.XMLParser(encoding='utf-8'))
        pages = charactor_level_parsing(tree)
        return pages
    else:
        print("pdf2info doesn't support pdf version < 1.7 so it should be separeted!",ver)
        subpro = subprocess.Popen(['pdftotext', '-bbox-layout', inputfile],
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT)
        stdout, stderr = subpro.communicate()

        with open(inputfile.replace(".pdf", '.html'), "r") as f:
            soup = BeautifulSoup(f.read(), 'html.parser')
            pages = []
            for p in soup.find_all('page'):
                height = float(p.get('height'))
                width = float(p.get('width'))
                r = []
                for line in p.find_all('line'):
                    xmax = float(line.get('xmax'))
                    xmin = float(line.get('xmin'))
                    ymax = float(line.get('ymax'))
                    ymin = float(line.get('ymin'))
                    text = " ".join([t.text for t in line.find_all('word')])
                    loc = [xmin, height - ymax, xmax, height - ymin]
                    r.append([",".join([str(l) for l in loc]), text])
                pages.append(r)
            os.remove(inputfile.replace(".pdf", '.html'))
            return pages


def pdf2json(en_graph_model, vn_graph_model, inputfile):
    """
    :param inputfile:
    :return:
    """
    try:
        pdf = PdfReader(inputfile)
    except Exception as e:
        pdf = None
        print(e)

    pages = pdfconvertor(inputfile)

    output = {}
    page_size = {}
    for i in range(len(pages)):
        output["page_%d" % i] = pages[i]
        if pdf:
            page_size["page_%d" % i] = pdf.pages[i].MediaBox
        else:
            page_size["page_%d" % i] = None
    print(output)

    offset = 0
    count = 0
    result = {}
    for p in output:
        result, offset, count, _, _ = get_textline(output[p], page_size[p], result, offset, count)

    result['name'] = inputfile.replace(".pdf", '.json').split("/")[-1]
    if len(result) <= 1:
        return []
    en_input_data, en_num_unknown_words = en_graph_model.feed_data(result)
    vn_input_data, vn_num_unknown_words = vn_graph_model.feed_data(result)
    if vn_num_unknown_words < en_num_unknown_words:
        print("select vietnamese model", vn_num_unknown_words, en_num_unknown_words)
        vn_tag = vn_graph_model.predict(vn_input_data)
        vn = rules(result, vn_tag)
        if len(vn) < 4:
            print("select english model", vn_num_unknown_words, en_num_unknown_words)
            en_tag = en_graph_model.predict(en_input_data)
            en = rules(result, en_tag)
            if len(en) > len(vn):
                return en
        return vn
    else:
        print("select english model", vn_num_unknown_words, en_num_unknown_words)
        en_tag = en_graph_model.predict(en_input_data)
        en = rules(result, en_tag)
        if len(en) < 4:
            print("select vietnamese model", vn_num_unknown_words, en_num_unknown_words)
            vn_tag = vn_graph_model.predict(vn_input_data)
            vn = rules(result, vn_tag)
            if len(vn) > len(en):
                return vn
        return en