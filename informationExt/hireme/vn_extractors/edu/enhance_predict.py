from hireme.vn_extractors.edu.custom_config import get_params
import os
from hireme.vn_extractors.edu.tag_model import TaggerModel
from hireme.preprocessing_data.ner_data import parsing_to_predict
from functools import reduce
from hireme.validation import date_parsing

val_func = {
    'year': lambda x: date_parsing(x),
}


def info_extraction(ps_and_slots, text_input ,keys = ['year', 'school','major'], add_keys=['level', 'degree'],threshold=3): # threshold for keys should be together
    blocks = []
    block = {}
    end = 0

    for ps in ps_and_slots:
        k = ps[0][0]
        p = [i for i in ps[1][1] if i != -1]
        if len(p) == 0:
            p = 0
        else:
            p = min(p)
        if len(block) == 0:
            end = p

        if ((k not in block or k not in keys or (k in keys and p-end<2)) and p-end<threshold) or k in add_keys:
            v_ps_0_1 = val_func.get(k, lambda x: [x])(ps[0][1])
            if len(v_ps_0_1) == 0:
                pass
            else:
                block[k] = block.get(k, []) + [v_ps_0_1[0]]
            if k in keys and k not in add_keys:
                end = p

        else:
            if p - end > 0:
                block['detail'] = text_input[end + 1:p]
                blocks.append(block)
                block = {}
            #start new block
            v_ps_0_1 = val_func.get(k, lambda x: [x])(ps[0][1])
            if len(v_ps_0_1)==0:
                pass
            else:
                block[k] = block.get(k, []) + [v_ps_0_1[0]]
            if k in keys:
                end = p

    #finis the end block

    if len(text_input[end + 1:])>0:
        block['detail'] = text_input[end + 1:]

    blocks.append(block)
    return blocks


def vn_get_edu_block(model, input, params):

    text_input, loc_input, _ = list(zip(*input))
    sents, loc_sents = parsing_to_predict(text_input, params['sequence_lengths'])

    slots, loc_slots =  model.predict(sents, params, loc=loc_sents)
    slots = reduce(lambda x,y:x+y, slots)
    loc_slots = reduce(lambda x,y:x+y, loc_slots)

    ps_and_slots = list(zip(slots, loc_slots))

    return info_extraction(ps_and_slots, text_input)


def vn_get_edu_model():
    params = get_params()

    params.update({
        'model_path': os.path.join(params['root_dir'],
                                   os.path.join('data', os.path.join('model', os.path.join('edu', 'models')))),
    })

    model = TaggerModel(params)

    return model, params


if __name__ == '__main__':

    model, params = vn_get_edu_model()
    examples = [[]]
    for input in examples:
        print(vn_get_edu_block(model, input, params))