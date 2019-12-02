from hireme.en_extractors.info.custom_config import get_params
import os
from hireme.en_extractors.info.tag_model import TaggerModel
from hireme.preprocessing_data.ner_data import parsing_to_predict
from functools import reduce
from hireme.validation import date_parsing

val_func = {
    #'dob':lambda x: date_parsing(x),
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

    examples = [[['name Cory Hai Ha', [243, 99, 415, 124], 0.99], ['coryha54@gmail.com', [403, 163, 505, 177], 0.99], ['(240) 537-8221', [403, 179, 472, 193], 0.99], ['Frederick, MD 21703', [403, 195, 506, 209], 0.99]]]
    for input in examples:
        print(en_get_info_slot(model, input, params))