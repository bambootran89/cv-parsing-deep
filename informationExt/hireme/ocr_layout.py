import re
import subprocess
from bs4 import BeautifulSoup
import os
from pdfrw import PdfReader


def pdftotext_converter(inputfile):
    subpro = subprocess.Popen(['pdfinfo', inputfile],
                              stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
    num_pages = 1
    for line in subpro.stdout.readlines():
        if "Pages:" in str(line):
            try:
                num_pages = int(re.findall("\d+", str(line))[0])
            except:
                print(line)
    pages = []
    page_size = []
    for i in range(num_pages):
        subpro = subprocess.Popen(['pdftotext', '-f', str(i + 1), '-bbox-layout', inputfile],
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
            page_size.append([width, height])
    os.remove(inputfile.replace(".pdf", '.html'))
    return pages, page_size


def pdftohtml_converter(inputfile): # verified
    pages = []
    page_size = []
    try:
        pdf = PdfReader(inputfile)
    except Exception as e:
        pdf = None
        print(e)

    subpro = subprocess.Popen(['pdftohtml', '-xml', "-fontfullname","-nodrm", "-i", inputfile],
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT)
    stdout, stderr = subpro.communicate()
    map_id_font = {}
    with open(inputfile.replace(".pdf", '.xml'), "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read())
        for p in soup.find_all('page'):
            height = float(p.get('height'))
            width = float(p.get('width'))
            number = int(p.get('number')) - 1
            _,_, ptw, pth = pdf.pages[number].MediaBox
            ptw, pth = float(ptw), float(pth)
            for f in p.find_all('fontspec'):
                r = [f.get('color'), f.get('family'), f.get('size')]
                id = f.get('id')
                map_id_font[id] = r
            r = []
            for line in p.find_all('text'):
                xmin = float(line.get('left')) * ptw/width
                ymin = float(line.get('top')) * pth/height
                h = float(line.get('height')) * pth/height
                w = float(line.get('width')) * ptw/width
                xmax = xmin + w
                ymax = ymin + h
                text = line.text
                font = map_id_font[line.get('font')]
                loc = [xmin, pth - ymax, xmax, pth - ymin]
                r.append([",".join([str(l) for l in loc]), text] + font[:2])
            pages.append(r)
            page_size.append([ptw, pth])
    os.remove(inputfile.replace(".pdf", '.xml'))
    return pages, page_size


if __name__ == '__main__':
    import glob
    finputs = glob.glob("../../bugs/*/*pdf")
    for inputfile in finputs:
        pages,_ = pdftohtml_converter(inputfile)
        print(pages)