from hireme.extractors.info.custom_config import get_params
import os
from hireme.extractors.info.tag_model import TaggerModel

if __name__ == '__main__':
    params = get_params()

    params.update({
        'model_path': os.path.join(params['root_dir'],
                                   os.path.join('data', os.path.join('model', os.path.join('info', 'models')))),
    })

    model = TaggerModel(params)
    sentence = [{'entities':[],'text':'Le Nhat Dinh$\u200b, 1989$Email lenhatdinh@gmail.com$Mobile phone : 0973 372 353'}]
    print(model.predict(sentence, params))
