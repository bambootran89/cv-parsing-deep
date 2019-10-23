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


def pdf_converter(inputfile):
    subpro = subprocess.Popen(['pdfinfo', inputfile],
                              stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
    num_pages= 1
    for line in subpro.stdout.readlines():
        if "Pages:" in str(line):
            try:
                num_pages = int(re.findall("\d+", str(line))[0])
            except:
                print(line)
    pages = []
    for i in range(num_pages):
        subpro = subprocess.Popen(['pdftotext','-f', str(i+1),'-bbox-layout', inputfile],
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT)
        stdout, stderr = subpro.communicate()
        with open(inputfile.replace(".pdf", '.html'), "r") as f:
            soup = BeautifulSoup(f.read(), 'html.parser')
            p = soup.find('page')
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

    pages = pdf_converter(inputfile)

    output = {}
    page_size = {}
    for i in range(len(pages)):
        output["page_%d" % i] = pages[i]
        if pdf:
            page_size["page_%d" % i] = pdf.pages[i].MediaBox
        else:
            page_size["page_%d" % i] = None

    offset = 0
    count = 0
    result = {}
    for p in output:
        result, offset, count, _ = get_textline(output[p], page_size[p], result, offset, count)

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