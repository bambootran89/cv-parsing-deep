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
    sentence = ['PERSONAL INFORMATION$Full name$\u200b\u200bLe Nhat Dinh$Date of birth : July 28$\u200b, 1989$Place of birth : Thai Binh$Email lenhatdinh@gmail.com$Mobile phone : 0973 372 353$Skype : nhatdinhitk9$Permanent : My Dinh 2 - Tu Liem District - Ha$Address Noi$Github https://github.com/dinhln89$']
    print(model.predict(sentence, params))
