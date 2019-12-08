from hireme.vn_extractors.info.custom_config import get_params
from hireme.vn_extractors.info.preprocessing import create_data
import os
from hireme.vn_extractors.info.tag_model import TaggerModel
from hireme.vn_extractors.tagger_utils import acc_f1, levenshtein_acc_f1
import re
if __name__ == '__main__':
    params = get_params()

    params.update({
        'model_path': os.path.join("../",
                                   os.path.join('data', os.path.join('model', os.path.join('info', 'models')))),
        'data_file': "../../../../ner_data/vietnamese/info_ner.txt",
        'vn_embedding': "../../../../embedding/baomoi.window2.vn.model.magnitude"
    })
    ner_limit = set(
        [re.sub("B-|I-|O", "", s) for s in params['id_to_iob'].values() if len(re.sub("B-|I-|O", "", s)) > 0])
    data_inputs_test, data_inputs = create_data(params)
    model = TaggerModel(params)
    for d in [0.0]:
        print("drop: ", d)
        p, t= model.evaluate(params, data_inputs_test, d)
        print("acc_f1: ", acc_f1(p,t, keys=ner_limit))
        print("levenshtein_acc_f1: ", levenshtein_acc_f1(p, t, keys=ner_limit))