install: pdfminer
python3 setup.py install

run:
python cv-parsing.py -i <input file .pdf> -o <output file .json>
