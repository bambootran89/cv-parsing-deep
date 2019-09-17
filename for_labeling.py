#!/usr/bin/env python
# coding: utf-8
__author__ = 'bamboo'
import os
import xml.etree.ElementTree as ET
import glob
import json
from hireme.pdf2info import charactor_level_parsing
import re
finputs = glob.glob("not_labeled/error_check/*pdf")
done_inputs = set([re.sub(".json","",f.split("/")[-1]) for f in glob.glob("not_labeled/error_check/*json")])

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