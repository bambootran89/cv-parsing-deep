from hireme.en_extractors.info.custom_config import get_params
import os
from hireme.en_extractors.info.tag_model import TaggerModel
from hireme.preprocessing_data.ner_data import parsing_to_predict
from functools import reduce
from hireme.validation import date_parsing

val_func = {
    'dob':lambda x: date_parsing(x),
}


def info_extraction(ps_and_slots, text_input ,keys = [], threshold=3): # threshold for keys should be together
    info = {}
    pre = 0
    for ps in ps_and_slots:
        p = [i for i in ps[1][1] if i !=-1]
        if len(p)==0:
            p = pre
        else:
            p = min(p)

        key = ps[0][0]
        if p - pre>threshold:
            info[key] = val_func.get(key, lambda x:[x])(ps[0][1])
        else:
            info[key] = info.get(key, []) + val_func.get(key, lambda x:[x])(ps[0][1])
        pre = p

    return info


def en_get_info_slot(model, input, params):

    text_input, loc_input, _ = list(zip(*input))
    sents, loc_sents = parsing_to_predict(text_input, params['sequence_lengths'])

    slots, loc_slots =  model.predict(sents, params, loc=loc_sents)
    slots = reduce(lambda x,y:x+y, slots)
    loc_slots = reduce(lambda x,y:x+y, loc_slots)

    ps_and_slots = list(zip(slots, loc_slots))

    return info_extraction(ps_and_slots, text_input)


def en_get_info_model():
    params = get_params()

    params.update({
        'model_path': os.path.join(params['root_dir'],
                                   os.path.join('data', os.path.join('model', os.path.join('info', 'models')))),
    })

    model = TaggerModel(params)

    return model, params


if __name__ == '__main__':

    model, params = en_get_info_model()

    examples = [[['“I’m always', [113, 30, 166, 42], 0.9875269],
                 ['accumulate', [113, 51, 163, 62], 0.95349056],
                 ['knowledge', [113, 61, 160, 72], 0.9571644],
                 ['everyday.', [113, 71, 156, 82], 0.8461686],
                 ['Therefore, I', [113, 81, 165, 92], 0.99280447],
                 ['seek', [113, 91, 136, 102], 0.9866739],
                 ['opportunities ”', [113, 101, 178, 112], 0.92031217],
                 ['Linh Duc Nguyen', [32, 124, 149, 141], 0.99999964],
                 ['June 17, 1996', [54, 172, 117, 185], 1.0],
                 ['nguyenduclinh.fjc@gmail.com', [54, 195, 190, 208], 1.0],
                 ['(+84) 903 150 343', [54, 219, 137, 233], 1.0],
                 ['21/1 4 street, sector 2, Tam', [54, 243, 180, 256], 0.9999802],
                 ['Phu district, Thu Duc county,', [54, 254, 183, 268], 1.0],
                 ['Ho Chi Minh city', [54, 265, 133, 278], 0.99997497]]]
    for input in examples:
        print(en_get_info_slot(model, input, params))