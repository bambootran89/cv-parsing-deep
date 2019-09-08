#!/usr/bin/env python
# coding: utf-8
__author__ = 'bamboo'
import os
import xml.etree.ElementTree as ET
import glob
import json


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

import re
finputs = glob.glob("not_labeled/vietnamese/*pdf")
done_inputs = set([re.sub(".json","",f.split("/")[-1]) for f in glob.glob("not_labeled/vietnamese/*json")])

for inputfile in finputs:
    check = re.sub(".pdf","",inputfile.split("/")[-1])
    if check in done_inputs:
        print("skip! ",inputfile)
        continue

    cmd = "pdf2txt.py -S -o '%s' '%s'" % (inputfile.replace(".pdf", '.xml'), inputfile)
    print(cmd)

    os.system(cmd)

    with open(inputfile.replace(".pdf", '.xml')) as f:
        original_response = f.read()
    os.remove(inputfile.replace(".pdf", '.xml'))

    fixed = original_response.replace('', '')
    try:
        tree = ET.fromstring(fixed, ET.XMLParser(encoding='utf-8'))
        pages = charactor_level_parsing(tree)

        output = {}
        for i in range(len(pages)):
            output["page_%d" % i] = pages[i]

        with open(inputfile.replace(".pdf", '.json'), 'w', encoding='utf8') as outfile:
            json.dump(output, outfile, ensure_ascii=True, sort_keys=True, indent=4)
    except:
        print(" error at this: ", inputfile)
        os.remove(inputfile)