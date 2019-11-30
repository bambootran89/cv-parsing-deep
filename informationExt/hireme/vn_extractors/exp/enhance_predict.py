from hireme.vn_extractors.exp.custom_config import get_params
import os
from hireme.vn_extractors.exp.tag_model import TaggerModel
from hireme.preprocessing_data.ner_data import parsing_to_predict
from functools import reduce
import json
import unicodedata
import re

from hireme.validation import date_parsing

val_func = {
    'year': lambda x: date_parsing(x),
    'campany': lambda x: [] if len(x)<3 else [x],
}


def info_extraction(ps_and_slots, text_input, keys=['year', 'campany', 'title'], add_keys=['skill'],
                    threshold=3):  # threshold for keys should be together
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

        if ((k not in block or k not in keys or (k in keys and p - end < 2)) and p - end < threshold) or k in add_keys:
            v_ps_0_1 = val_func.get(k, lambda x: [x])(ps[0][1])
            if len(v_ps_0_1) == 0:
                pass
            else:
                block[k] = block.get(k, []) + [(v_ps_0_1[0], p)]

            if k in keys and k not in add_keys:
                end = p

        else:
            if p - end > 0:
                block['detail'] = [(text_input[end + 1:p], list(range(end + 1, p, 1)))]
                blocks.append(block)
                block = {}
            # start new block
            v_ps_0_1 = val_func.get(k, lambda x: [x])(ps[0][1])
            if len(v_ps_0_1)==0:
                pass
            else:
                block[k] = block.get(k, []) + [(v_ps_0_1[0], p)]
            if k in keys:
                end = p

    # finish the end block

    if len(text_input[end + 1:]) > 0:
        block['detail'] = [(text_input[end + 1:], list(range(end + 1, len(text_input), 1)))]

    blocks.append(block)
    blocks = add_company_from_year(blocks, text_input)
    blocks = formating(blocks)
    return blocks


def add_company_from_year(blocks, text_input, threshold=0.6):
    r = []
    for b in blocks:
        if 'year' in b and 'campany' not in b:
            if len(b['year']) > 1:
                print("must considering error here")
            p = b['year'][0][-1]
            for i in [p - 1, p, p + 1, p + 2, p - 2]:
                try:
                    text = text_input[i]
                    is_upper = [ch.isupper() for ch in list(text) if not ch.isspace()]
                    if sum(is_upper) / (len(is_upper) + 1e-6) > threshold \
                            and unicodedata.normalize("NFD", "PROJECT").lower() not in unicodedata.normalize("NFD",text).lower() \
                            and unicodedata.normalize("NFD", "EXPERIENCE").lower() not in unicodedata.normalize("NFD", text).lower():
                        b['campany'] = [(text, i)]
                        # back tracking
                        while True:
                            i=i-1
                            if i<0:
                                break
                            text = text_input[i]
                            is_upper = [ch.isupper() for ch in list(text) if not ch.isspace()]
                            if sum(is_upper) / (len(is_upper) + 1e-6) < threshold:
                                break
                            else:
                                b['campany'] = [(text, i)]+b['campany']

                        if len(b['campany']) > 3:
                            b['campany'] = []
                        break


                    if unicodedata.normalize("NFD", "company").lower() in unicodedata.normalize("NFD",text).lower():
                        b['campany'] = [(text, i)]
                        break
                except:
                    pass

            if 'campany' not in b and 'title' in b:
                #check mixing up and low case for all
                for title, i in b['title']:
                    up = []
                    low = []
                    for word in title.split(" "):
                        if word==str(word).upper() and len(re.findall("[a-zA-z]",word))>0:
                            up.append(word)
                        else:
                            low.append(word)
                    if len(up)>0 and len(low)>0:
                        b['campany'] = b.get('campany',[]) + [(" ".join(up), i)]

        r.append(b)
    blocks = r
    r = []

    def should_merge(b, r):
        result = ('year' not in b and len(r) > 0) or \
                ('year' in b and len(r) > 0
                 and ('campany' not in b or len(b['campany']) == 0)
                 and 'year' not in r[-1])
        if not result:
            if len(r)>0 and len(r[-1].get('detail',[]))<=2 and len(b.get('campany',[]))==0 and 'year' in b:
                result = True
        return result

    for b in blocks:

        if should_merge(b, r):
            for k in ['year','skill', 'detail', 'title', 'campany']:
                r[-1][k] = r[-1].get(k, []) + b.get(k, [])
        else:
            r.append(b)

        if 'campany' not in b and 'year' in b:
            for _, i in b['year']:
                b['campany'] = b.get("campany",[]) + [(date_parsing(text_input[i], get_text=True),i)]



    return r


def formating(blocks):
    r = []
    for b in blocks:
        for k in b:
            if len(b[k]) > 0:
                b[k] = list(zip(*b[k]))[0]
        if len(b) > 1:
            for k in b:
                b[k] = list(b[k])
            r.append(b)

    # relabing Campany to l
    blocks = r
    r = []
    for b in blocks:
        if 'campany' in b:
            for item in b['campany']:
                if unicodedata.normalize("NFD", "senior").lower() in unicodedata.normalize("NFD", item).lower() or \
                        unicodedata.normalize("NFD", "junior").lower() in unicodedata.normalize("NFD", item).lower():
                    try:
                        b['campany'].remove(item)
                    except:
                        print("can not remove", item)
                        pass
                    k = 'title'
                    b[k] = b.get(k, []) + [item]
        r.append(b)
    return r


def vn_get_exp_block(model, input, params):
    text_input, loc_input, _ = list(zip(*input))
    sents, loc_sents = parsing_to_predict(text_input, params['sequence_lengths'])

    slots, loc_slots = model.predict(sents, params, loc=loc_sents)
    slots = reduce(lambda x, y: x + y, slots)
    loc_slots = reduce(lambda x, y: x + y, loc_slots)
    ps_and_slots = list(zip(slots, loc_slots))

    return info_extraction(ps_and_slots, text_input)


def vn_get_exp_model():
    params = get_params()

    params.update({
        'model_path': os.path.join(params['root_dir'],
                                   os.path.join('data', os.path.join('model', os.path.join('exp', 'models')))),
    })

    model = TaggerModel(params)

    return model, params


if __name__ == '__main__':

    model, params = vn_get_exp_model()

    examples = []
    for input in examples:
        r = vn_get_exp_block(model, input, params)
        print(json.dumps(
            r,
            sort_keys=True,
            indent=4,
            separators=(',', ': ')
        ))