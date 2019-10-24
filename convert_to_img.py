import glob
from pdfrw import PdfReader
from pdf2image import convert_from_path
import re
import sys
if __name__ == '__main__':

    if len(sys.argv)==1:
        folder = glob.glob("bugs/*/*pdf")
    else:
        folder = glob.glob(sys.argv[1])

    for f in folder:
        try:
            pdf = PdfReader(f)
            for i in range(len(pdf.pages)):
                x = float(pdf.pages[i].MediaBox[-2])
                y = float(pdf.pages[i].MediaBox[-1])
                print(f, i)
                pages = convert_from_path(f,
                                          dpi=1000,
                                          first_page=i+1,
                                          last_page=i+2,
                                          size=(x, y))
                pages[0].save(re.sub(".pdf", "page_%s.jpeg" %i , f), 'JPEG')
        except:
            print("can not do at ", f )
