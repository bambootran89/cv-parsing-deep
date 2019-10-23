# Welcome to hireme 👋
![Version](https://img.shields.io/badge/version-1.0-blue.svg?cacheSeconds=2592000)
[![Documentation](https://img.shields.io/badge/documentation-yes-brightgreen.svg)](https://github.com/kefranabg/readme-md-generator#readme)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://github.com/kefranabg/readme-md-generator/graphs/commit-activity)

![Problem Statement](git_data/problem_statement.png)

HR Departments or headhunters read manually applicant's resumes to seek the matched candidate.
Recruiters must read all information what applicant lists in CV and then input them to HR system even thought they will reject the applicant. 
Another HR system can read structured data to process applicant, for example job matching system can give recruiter a score to help recruiter make decision if reject or accept this applicant so the quality of input takes crucial important role. 
the applicants want to make the recruiter impressed by beautiful CVs so the cv form is so diverse then 
the all processes couldn't be done automatically in several seconds because of reading manually. 
Reading manually is bottleneck because there are enough intelligent, accuracy tool for this task. We can see some issues I listed in the above figure if we use the current tools for example pdftotext, pdfminer.
We applied AI to solve this challenge to become a game changer for HR system. 
Well, These are some features we bring thi this tool: 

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
  + just use default in linux (pdftotext)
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
- Why don't we apply rule base?
  + The form is so diverse, It must be take many years to write rules without conflict for just current form.
  + It's so difficult to maintain rules
  + CV-form is changing day by day. 
  + we did and got a live pain lesson because we tried this solution and then it failed. 
- why do we use deep learning?
  + Even though form is so variable but the information in CV is ussually constructed into blocks. if people can recognize the block information, we can train AI like that way.
  + Deep neural network can observe thousand cv forms through training phase and then reading similar to recruiters do.
  + easily maitaining up-new comming form
  + can scale up thise solution to anather task, for example reading job description.
- The simple deep learning approach is textline classification. But it remains the flowwing issues:
  + it removes an important information when we write cv is location
  + if we tried to add location by simple form (x,y), it's really hard to show the relation among textline. For example if 9/8 1997 is nextto Name or telephone number, it should be classify into basic infomation but if  9/8 1997 is nextto company name, it should be working history.
  + OCR tool and Layout analysis can be wrong so it will be a challenge for clasify mistake or ambiguous textline. However, It can be classified more accuracy if the textline is placed nextto  its meaningfull neighborhood.
  + Event though we add more features like textline font, font size and so on. the accuracy is still low because the applicant's form so diverse 
- what is our solution?
  + We design our network to embedding both language contextual meaning and the location reflected by the relation among textline's neighborhood.
  + RNN network (for example Bi-GRU, Bi-LSTM) is used to embedding language contextual meaning.
  + Graph network (For example graphcnn, Graph Attention) is applied to embedding the relation among textline's neighborhood.
  + Using U-Net to make info flow is transfered efectively in segmentation task.
  + To get high accuracy we apply many training techniques
  + Do agmentation data to make our solution more general can get acceptable result for new cv form.

## Deep Network
![Architecture](git_data/Slide1.png)

## Next Plan
+ I will build knowledge graph for job matching task.
+ Apply ranking deep network to make job matching perfect.


## Author

👤 **bambootran89/vimentor**

* Website: https://gitlab.com/bambootran89 https://vimentor.com/vi
* Github: [@https://gitlab.com/bambootran89/cv-parsing-deep](https://github.com/https://gitlab.com/bambootran89/cv-parsing-deep)