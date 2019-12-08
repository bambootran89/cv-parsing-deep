from hireme.vn_extractors.info.custom_config import get_params
from hireme.vn_extractors.info.preprocessing import create_data
import os
from hireme.vn_extractors.info.tag_model import TaggerModel


if __name__ == '__main__':
    params = get_params()

    params.update({
        'model_path': os.path.join("../",
                                   os.path.join('data', os.path.join('model', os.path.join('info', 'models')))),
        'data_file': "../../../../ner_data/vietnamese/info_ner.txt",
        'vn_embedding': "../../../../embedding/baomoi.window2.vn.model.magnitude"
    })

    data_inputs_test, data_inputs = create_data(params)
    model = TaggerModel(params)

    # train example
    model.train(params, data_inputs, data_inputs_test)


