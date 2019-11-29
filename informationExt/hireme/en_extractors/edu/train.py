from hireme.en_extractors.edu.custom_config import get_params
from hireme.en_extractors.edu.preprocessing import create_data
import os
from hireme.en_extractors.edu.tag_model import TaggerModel


if __name__ == '__main__':
    params = get_params()

    params.update({
        'model_path': os.path.join(params['root_dir'],
                                   os.path.join('data', os.path.join('model', os.path.join('edu', 'models')))),
        'data_file': "../../../../ner_data/english/edu_ner.txt"
    })

    data_inputs_test, data_inputs = create_data(params)
    model = TaggerModel(params)

    # train example
    model.train(params, data_inputs, data_inputs_test)