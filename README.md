# Welcome to hireme 👋
![Version](https://img.shields.io/badge/version-1.0-blue.svg?cacheSeconds=2592000)
[![Documentation](https://img.shields.io/badge/documentation-yes-brightgreen.svg)](https://github.com/kefranabg/readme-md-generator#readme)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://github.com/kefranabg/readme-md-generator/graphs/commit-activity)

- parsing unstructured cv/resume to structured data
- enalbe AI in HR system
- support variable cv/resume forms


### 🏠 [Homepage](https://gitlab.com/bambootran89/cv-parsing-deep)

## Prerequisites

- python >=3.6
- gensim==3.6.0
- scipy==1.2.0
- matplotlib==3.1.1
- xmltodict==0.11.0
- Cython==0.28.4
- typing==3.6.6
- embeddings==0.0.4
- numpy==1.16.0
- tensorflow==1.13.1
- requests==2.22.0
- pdfrw==0.4
- setuptools==40.4.3
- wget==3.2
- opencv_python==3.4.2.17
- pdf2image==1.9.0
- six==1.11.0
- lxml==4.2.5
- nltk==3.3
- PyQt4==4.11.4
- PyQt5==5.13.1
- beautifulsoup4==4.8.1
- python_dateutil==2.8.0
- sip==5.0.0
- scikit_learn==0.21.3
- visualization==0.0.6

## Embedding
- [English](http://nlp.stanford.edu/data/glove.840B.300d.zip)
- [Vietnamese](https://drive.google.com/open?id=1LV9z1RXkEg0niuC15jcW2JeeYDilXiiC) (https://github.com/sonvx/word2vecVN)

## Preparing CVs and constructing them similar to the flowing example
    new_cvs/
    ├── english
    │   ├── test
    │   └── train
    │       ├── ASP_NET_NET_1570356450.pdf
    │       ├── Account_Executive_1568448960.pdf
    └── vietnamese
        ├── test
        └── train
            ├── Assistant_Manager_Leasing_FnB_1569744591.pdf
            ├── CV_B_C_S_TH_Y_TR_N_NG_C_B_O_TR_NG_1568811790.pdf
- english CVs have to be placed at english subfolder and vietnamese have to be in vietnamese subfolder
- we have to separate train and test set for each english or vietnamese version

## Labeling
- We should label area on cv, for example, 'info' is label tag for area of 'basic infomation'
 the following are area infor and label tag respectively:
  + basic infomation (info)
  + education (edu)
  + certificates (cert)
  + training and course (course)
  + experience (exp)
  + project (project)
  + skill (skill)
  + publication (pub)
  + reference (ref)

- Download [labelImg](https://github.com/tzutalin/labelImg.git) tool
  + git clone https://github.com/tzutalin/labelImg.git
  + Following [Installation](https://github.com/tzutalin/labelImg/blob/master/README.rst)
- Converting pdf-type CVs to image
  + python convert_to_img.py new_cvs/\*/\*/\*pdf
- Start Labeling: 
  + python3 labelImg/labelImg.py
  + ![example](git_data/labeling_tool_example.jpg)


## PDF OCR
This version only focuses on core part (information extraction). On next version, we may add OCR model to not only support pdf but also image.
We use 2 tools to do OCR that are pdftotext(os default tool) and [pdf2text](https://github.com/euske/pdfminer)

- [Download](https://github.com/euske/pdfminer): git clone https://github.com/euske/pdfminer.git
- Following [Installation](https://github.com/euske/pdfminer/blob/master/README.md)
- an ocr json output contains information of font, line location, text of a original parsing pdf file.
  + python for_labeling.py new_cvs/\*/\*/\*pdf

## Make Training/Testing data
We have to combine all of OCR output and labled-image output to make training/val/testing data for next step
- Add new labeled folder to [english preprocessing](informationExt/hireme/preprocessing_data/en_sum_data.py) and [vietnamese proprocessing](informationExt/hireme/preprocessing_data/vn_sum_data.py)
- cd informationExt/hireme/preprocessing_data
- run: 
  + python en_sum_data.py
  + python vn_sum_data.py
- [output](informationExt/hireme/data) *json files

## Training
- Create Environment: export PYTHONPATH=**/cv-parsing-deep/informationExt/
- If we change dataset we should remove cache first by: rm -rf vn_cache en_cache. And if we just tune model by change graph we don't need remove cache to speed up tuning progress
- Train english model: CUDA_VISIBLE_DEVICES=0 sh hireme/vn_train.sh
- Train vietnamese model: CUDA_VISIBLE_DEVICES=0 hireme/vn_train.sh

## Install

- OCR: 
  + [Download](https://github.com/euske/pdfminer): git clone https://github.com/euske/pdfminer.git
  + Following [Installation](https://github.com/euske/pdfminer/blob/master/README.md)
- hireme:
  + [Download](https://gitlab.com/bambootran89/cv-parsing-deep): git clone https://gitlab.com/bambootran89/cv-parsing-deep.git
  + cd cv-parsing-deep
  + pip install -r requirements.txt
  + (if we want to install) python3 setup.py install
  + (Make environment) export PYTHONPATH=**/cv-parsing-deep/informationExt/


## Inference

- open terminal and cd to project
- export PYTHONPATH=**/cv-parsing-deep/informationExt/
- python3 main.py - ![result](git_data/python_example.jpg)
- OR jupyter notebook ![jupyter](git_data/result_example.jpg)

## Key Idea
to be continue

## Deep Network
to be contine

## Next Plan
to be contine


## Author

👤 **bambootran89/vimentor**

* Website: https://gitlab.com/bambootran89 https://vimentor.com/vi
* Github: [@https://gitlab.com/bambootran89/cv-parsing-deep](https://github.com/https://gitlab.com/bambootran89/cv-parsing-deep)