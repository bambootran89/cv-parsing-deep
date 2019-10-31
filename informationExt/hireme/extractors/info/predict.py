from hireme.extractors.info.custom_config import get_params
import os
from hireme.extractors.info.tag_model import TaggerModel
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
                                   os.path.join('data', os.path.join('model', os.path.join('info', 'models')))),
    })

    model = TaggerModel(params)
    print()
    inputs = [['Ajay Adhikary',
              'Phone: (M)',
              '91- 9959711149',
              'e-mail: ajaymili@gmail.com'],
             ['Name:',
              'Lê Duy Hoàng.'
              'Date of birth: 02/08/1993.'
              'University:',
              'Address: 106 Trần Nhân Tôn, P.2, Q.10, HCM.',
              'Email:',
              'hoangld.dev@gmail.com',
              'Skype:',
              'hoangld_dev.',
              'Current position: Senior Software Engineer.',
              'Phone:',
              '0963 246 516.']
             ]
    for input in inputs:
        print(get_info_slot(model, input))

