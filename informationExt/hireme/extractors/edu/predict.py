from hireme.extractors.edu.custom_config import get_params
import os
from hireme.extractors.edu.tag_model import TaggerModel
from hireme.preprocessing_data.ner_data import parsing_to_predict


def get_info_slot(model, input):
    sentence = parsing_to_predict(input, params['sequence_lengths'])
    output = set()
    for s in model.predict(sentence, params):
        output.update(s)
    return output


if __name__ == '__main__':
    params = get_params()

    params.update({
        'model_path': os.path.join(params['root_dir'],
                                   os.path.join('data', os.path.join('model', os.path.join('edu', 'models')))),
    })

    model = TaggerModel(params)
    print()
    inputs = [[ 'EDUCATION',
                'Sept 2011 - Mar 2015 Công Thương TPHCM University',
                'Major: Information Technology'],
             ['EDUCATION',
            'VNUHCM-University of Science (HCMUS)',
            'Sep 2015 - Present',
            'Information Technology.',
            'University of Economics Ho Chi Minh City (UEH)',
            'Sep 2014 - Dec 2014',
            'International business studies.',],
              ['EDUCATION',
                'August 2014 - June 2018',
                'Da Nang University of Economics',
                'Major: Foreign Traide',
                'GPA: 3.1/4.0'],
              ['UNIVERSITY OF TRANSPORT AND COMMUN ICATIONS SEP 2007 – JUL 2011',
            'Bachelor of Information Technology',
            'construction Data Center',
            'ADVANCED NETWORKS TE CHNOLOGY (ADTEK) MAY 2011 – MAY 2013',
            '❖ Networks Engineer: Install and troubleshoot network with technology Extreme Networks',
            'T RA IN IN G C OU RS ES & CERT IF IC AT ES',
            '❖ Linux Professional Institute Certification (LPIC) training course (2014)',
            '❖ Cisco Certified Network Associate(CCNA) training course (2012)',
            '❖ Microsoft Certified IT Professional (MCITP) training course (2014)',
            '❖ VCP VMWare 6.5 (2017)'],
              ['EDUCATION',
            'MASTER OF SCIENCE, MARKETING',
            'University of Queen Mary | 2014 - 2016',
            'London, UK',
            'BACHELOR OF SCIENCE, BUSINESS MANAGEMENT',
            'University of East Anglia | 2011 - 2014',
            'Norwich, UK']
              ]
    for input in inputs:
        print(get_info_slot(model, input))

