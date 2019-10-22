#!/usr/bin/env python
# coding: utf-8
__author__ = 'bamboo'
import os
import xml.etree.ElementTree as ET
import glob
import json
from hireme.pdf2info import charactor_level_parsing, pdfconvertor
import re
finputs = glob.glob("bugs/english/*pdf")
done_inputs = set() #set([re.sub(".json","",f.split("/")[-1]) for f in glob.glob("cvs_need_check/*/*/*json")])

for inputfile in finputs:
    check = re.sub(".pdf","",inputfile.split("/")[-1])
    if check in done_inputs:
        print("skip! ",inputfile)
        continue

    pages = pdfconvertor(inputfile)
    output = {}
    for i in range(len(pages)):
        output["page_%d" % i] = pages[i]

    with open(inputfile.replace(".pdf", '.json'), 'w', encoding='utf8') as outfile:
        json.dump(output, outfile, ensure_ascii=True, sort_keys=True, indent=4)


