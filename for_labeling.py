#!/usr/bin/env python
# coding: utf-8
__author__ = 'bamboo'
import glob
import json
from hireme.ocr_layout import pdftotext_converter, pdftohtml_converter
import re

import sys
if __name__ == '__main__':
    if len(sys.argv)==1:
        finputs = glob.glob("new_cvs/*/*/*pdf")
        done_inputs = set() #set([re.sub(".json","",f.split("/")[-1]) for f in glob.glob("bugs/english/*pdf")])
    else:
        finputs = glob.glob(sys.argv[1])
        done_inputs = set() #set([re.sub(".json", "", f.split("/")[-1]) for f in glob.glob(sys.argv[1])])

    for inputfile in finputs:
        check = re.sub(".pdf","",inputfile.split("/")[-1])
        if check in done_inputs:
            print("skip! ",inputfile)
            continue

        pages,_ = pdftohtml_converter(inputfile)
        output = {}
        for i in range(len(pages)):
            output["page_%d" % i] = pages[i]

        with open(inputfile.replace(".pdf", '.json'), 'w', encoding='utf8') as outfile:
            json.dump(output, outfile, ensure_ascii=True, sort_keys=True, indent=4)