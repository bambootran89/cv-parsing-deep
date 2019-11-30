from hireme.en_extractors.exp.custom_config import get_params
import os
from hireme.en_extractors.exp.tag_model import TaggerModel
from hireme.preprocessing_data.ner_data import parsing_to_predict
from functools import reduce
import json
import copy
import unicodedata

from hireme.validation import date_parsing

val_func = {
    'year': lambda x: date_parsing(x),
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

                        break
                    if unicodedata.normalize("NFD", "company").lower() in unicodedata.normalize("NFD",text).lower():
                        b['campany'] = [(text, i)]
                        break
                except:
                    pass
        r.append(b)
    blocks = r
    r = []
    for b in blocks:
        if 'year' not in b and len(r) > 0:
            for k in ['skill', 'detail', 'title', 'campany']:
                r[-1][k] = r[-1].get(k, []) + b.get(k, [])
        else:
            r.append(b)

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


def en_get_exp_block(model, input, params):
    text_input, loc_input, _ = list(zip(*input))
    sents, loc_sents = parsing_to_predict(text_input, params['sequence_lengths'])

    slots, loc_slots = model.predict(sents, params, loc=loc_sents)
    slots = reduce(lambda x, y: x + y, slots)
    loc_slots = reduce(lambda x, y: x + y, loc_slots)
    ps_and_slots = list(zip(slots, loc_slots))

    return info_extraction(ps_and_slots, text_input)


def en_get_exp_model():
    params = get_params()

    params.update({
        'model_path': os.path.join(params['root_dir'],
                                   os.path.join('data', os.path.join('model', os.path.join('exp', 'models')))),
    })

    model = TaggerModel(params)

    return model, params


if __name__ == '__main__':

    model, params = en_get_exp_model()

    examples = [[['Work Experience', [246, 32, 346, 47], 0.9999974],
                 ['Therefore, I', [113, 81, 165, 92], 0.9435416],
                 ['Position: Middle Software Engineer', [269, 81, 394, 91], 1.0],
                 ['opportunities ”', [113, 101, 178, 112], 0.9177281],
                 ['• Role: - Research Computer Vision applied in Medicine', [288, 95, 483, 105], 1.0],
                 ['- Train Pneumonia detection with pre-trained CNN, achieve highest AUC within public',
                  [288, 109, 614, 119], 1.0],
                 ['kernel on Kaggle (as of 07/2019)', [249, 122, 365, 132], 0.99998397],
                 ['- Customize new format annotation tool', [288, 136, 452, 146], 1.0],
                 ['- Train object detection model', [288, 149, 419, 160], 1.0],
                 ['- Integrate AI to Android', [288, 163, 402, 173], 0.99999225],
                 ['- Develop new algorithm to convert landmark to rectangle', [288, 177, 514, 187], 0.9999999],
                 ['01/2019 - 06/2019: Inspectorio Viet Nam', [234, 196, 466, 206], 0.99999976],
                 ['Position: Software Engineer Intern (no contract)', [268, 213, 435, 223], 1.0],
                 ['• Role: - Research Natural Language Processing', [287, 227, 454, 238], 1.0],
                 ['- Apply K-means with tf-idf and LDA', [287, 241, 445, 251], 0.9999982],
                 ['- Research Zero-shot Text Classification with Semantic Knowledge', [287, 254, 546, 265], 0.9999996],
                 ['06/2017 - 09/2018: Global CyberSoft (Vietnam) JSC', [234, 270, 507, 281], 0.99999154],
                 ['Position: Bridge Software Engineer (08/2017 - 09/2018)', [268, 288, 463, 298], 0.9999999],
                 ['• Role: - Analyze system design under end user viewpoint', [287, 302, 487, 312], 1.0],
                 ['- Manage delivery and specifications', [287, 316, 441, 326], 1.0],
                 ['- Translate mail and specification received from customer', [287, 330, 512, 340], 0.9999997],
                 ['- Understand and deliver requirements to engineer', [287, 343, 486, 354], 0.99999624],
                 ['- Team work with team for status and information sharing', [287, 357, 512, 367], 0.9999886],
                 ['- Conduct meeting for weekly report', [287, 370, 440, 381], 0.9999996],
                 ['- Q&A to customer if necessary', [287, 384, 424, 394], 0.999909],
                 ['Position: Embedded Software Engineer (06/2017 - 07/2017)', [268, 401, 476, 411], 0.9992466],
                 ['• Role: - Translate and forward mail bi-directionally', [287, 415, 468, 426], 0.9999894],
                 ['- Conduct weekly meeting', [287, 429, 406, 439], 0.9999997],
                 ['- Research IT Company board development', [249, 443, 464, 453], 0.9999993],
                 ['- Coding & testing abstraction layer using UART, I2C with board model ***63N', [249, 456, 592, 467],
                  0.9999997],
                 ['- Coding a program using message queue to share data on Real Time Operating System',
                  [249, 470, 612, 480], 0.9999993],
                 ['with board model ***65N', [249, 483, 343, 494], 0.99958116]]]

    for input in examples:
        r = en_get_exp_block(model, input, params)
        print(json.dumps(
            r,
            sort_keys=True,
            indent=4,
            separators=(',', ': ')
        ))
