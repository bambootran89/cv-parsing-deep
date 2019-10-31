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
                'GPA: 3.1/4.0']
              ]
    for input in inputs:
        print(get_info_slot(model, input))

