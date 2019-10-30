from hireme.extractors.info.custom_config import get_params
from hireme.extractors.info.preprocessing import create_data
import os
from hireme.extractors.info.tag_model import TaggerModel
from hireme.extractors.tagger_utils import acc_f1, levenshtein_acc_f1

if __name__ == '__main__':
    params = get_params()
    print(os.path.join(params['root_dir']))

    params.update({
        'model_path': os.path.join(params['root_dir'],
                                   os.path.join('data', os.path.join('model', os.path.join('info', 'models')))),
        'data_file': "../../../../ner_data/info_ner.txt"
    })

    data_inputs_test, data_inputs = create_data(params)
    model = TaggerModel(params)
    for d in [0.0]:
        print("drop: ", d)
        p, t= model.evaluate(params, data_inputs_test, d)
        print("acc_f1: ", acc_f1(p,t))
        print("levenshtein_acc_f1: ", levenshtein_acc_f1(p, t))