import pandas as pd
from pdfrw import PdfReader
import re
from PIL import Image
import pytesseract
from pdf2image import convert_from_path
import numpy as np
import os
pytesseract.pytesseract.tesseract_cmd = r'tesseract'


def tesseract_converter(inputfile):
    pdf = PdfReader(inputfile)
    pages = []
    pages_size= []
    for i in range(len(pdf.pages)):
        p = convert_from_path(inputfile,first_page=i + 1, last_page=i + 2)

        p[0].save(re.sub(".pdf", ".jpeg", inputfile), 'JPEG')
        image = Image.open(re.sub(".pdf", ".jpeg", inputfile))
        image_width, image_height = image.size
        ocr = pytesseract.image_to_data(image, lang='eng')
        data = []
        for d in ocr.split("\n"):
            data.append(d.split("\t"))
        df = pd.DataFrame(data[1:], columns=data[0])[
            ['line_num', 'word_num', 'left', 'top', 'width', 'height', 'conf', 'text']]
        cur_num_line = -1
        need_add_to_line = False
        cur_line = []
        cur_loc = []
        r = []
        for i in range(len(df)):
            if int(df.line_num[i]) != cur_num_line:
                cur_num_line = int(df.line_num[i])
                need_add_to_line = False
                if len(cur_line) > 0 and len(cur_loc)>0:
                    cur_loc = np.array(cur_loc)
                    left_first = np.min(cur_loc[:, 0])
                    index_left_last = np.argmax(cur_loc[:, 0])
                    left_last = cur_loc[index_left_last, 0]
                    width_last = cur_loc[index_left_last, 2]

                    width = width_last + left_last - left_first
                    top = np.min(cur_loc[:, 1])
                    height = np.max(cur_loc[:, 3])

                    xmin = left_first
                    ymin = top
                    h = height
                    w = width
                    xmax = xmin + w
                    ymax = ymin + h

                    loc = [xmin, image_height - ymax, xmax, image_height - ymin]
                    r.append([loc, " ".join(cur_line)])
                    cur_line = []
                    cur_loc = []

            if int(df.line_num[i]) != 0 and int(df.word_num[i]) == 1:
                cur_num_line = int(df.line_num[i])
                need_add_to_line = True
                cur_line = []
                cur_loc = []

            if need_add_to_line:
                left = float(df.left[i])
                top = float(df.top[i])
                width = float(df.width[i])
                height = float(df.height[i])

                cur_line.append(df.text[i])
                cur_loc.append([left, top, width, height])
        pages.append(r)
        pages_size.append([image_width, image_height])

    os.remove(re.sub(".pdf", ".jpeg", inputfile))
    return pages, pages_size