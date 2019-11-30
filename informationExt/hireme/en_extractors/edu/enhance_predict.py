from hireme.en_extractors.edu.custom_config import get_params
import os
from hireme.en_extractors.edu.tag_model import TaggerModel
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


def en_get_edu_block(model, input, params):

    text_input, loc_input, _ = list(zip(*input))
    sents, loc_sents = parsing_to_predict(text_input, params['sequence_lengths'])

    slots, loc_slots =  model.predict(sents, params, loc=loc_sents)
    slots = reduce(lambda x,y:x+y, slots)
    loc_slots = reduce(lambda x,y:x+y, loc_slots)

    ps_and_slots = list(zip(slots, loc_slots))

    return info_extraction(ps_and_slots, text_input)


def en_get_edu_model():
    params = get_params()

    params.update({
        'model_path': os.path.join(params['root_dir'],
                                   os.path.join('data', os.path.join('model', os.path.join('edu', 'models')))),
    })

    model = TaggerModel(params)

    return model, params


if __name__ == '__main__':

    model, params = en_get_edu_model()
    examples = [[['Education', [63, 809, 123, 824], 0.9974653],
                 ['09/2018 - Present: John von Neumann Institute', [63, 834, 323, 845], 0.99997586],
                 ['Major: Master in Applied Math, Quantitative Computational Finance', [97, 852, 335, 862], 1.0],
                 ['GPA: 7.5/10.0', [97, 865, 150, 875], 0.99999976],
                 ['Module included: Computational Macro: 9.0, Machine Learning: 8.0, Quantitative Finance: 8.0', [97, 878, 425, 888], 1.0],
                 ['06/2018 - 06/2019: Deutsch Zentrum', [140, 896, 360, 906], 1.0],
                 ['Major: German Language Proficiency', [174, 914, 307, 924], 0.9999999],
                 ['Level: A1, A2', [174, 927, 226, 937], 0.99999213],
                 ['Module included: Speaking, Writing, Listening', [174, 940, 338, 951], 0.99984396],
                 ['10/2014 - 10/2018: Foreign Trade University', [218, 958, 466, 968], 1.0],
                 ['Major: Bachelor of Art, International Business Economics', [252, 975, 453, 985], 1.0],
                 ['GPA: 2.73/4.0', [252, 988, 304, 998], 0.99999917],
                 ['Module included: English: 8.4/10, General Information: 9.6/10, Strategic Management: 7.5/10', [252, 1001, 575, 1011], 0.99972266],
                 ['06/2018 - 06/2017: University of Science', [140, 1018, 372, 1029], 0.99999726],
                 ['Major: Web Development, Database', [174, 1036, 302, 1046], 0.99668],
                 ['Level: Course Certificate', [174, 1049, 263, 1059], 0.9999987],
                 ['Module included: HTML, CSS, Javascript, Jquery, Bootstrap, Microsoft SQL, NodeJS', [174, 1062, 472, 1072], 0.99962837],
                 ['01/2015 - 10/2016: Dong Du Japanese School', [63, 1079, 313, 1089], 1.0],
                 ['Major: Japanese Language Proficiency', [97, 1096, 233, 1107], 0.9999949],
                 ['Level: N2, N3, N4, N5', [97, 1110, 178, 1120], 0.99999124],
                 ['Module included: Speaking, Writing, Listening', [97, 1123, 261, 1133], 0.9999732],
                 ['Certificate', [68, 1164, 131, 1180], 0.9999998],
                 ['Extracurricular Activities', [254, 1164, 400, 1180], 0.98758435],
                 ['07/2019: Deutsch A2 Zertifikat 12/2014 - 12/2015: FJC Foreign Trade University Japanese Club', [59, 1197, 539, 1210], 1.0],
                 ['04/2018: VITEC IT Passport', [59, 1214, 161, 1225], 0.9999992],
                 ['Position: Dancer (12/2014 - 12/2015)', [274, 1214, 404, 1225], 0.99998975],
                 ['08/2017: TOEIC 850', [59, 1233, 136, 1243], 0.99999946],
                 ['• Role: Perform Japanese traditional dance Yosakoi at Japanese Culture Festival held in', [293, 1229, 596, 1239], 0.9999999],
                 ['08/2016: Japanese Proficiency N2', [59, 1251, 180, 1261], 0.9999978],
                 ['Vietnam, such as Haru Matsuri, Winter Day', [293, 1242, 446, 1253], 0.99998623],
                 ['• Skill gain: Teamwork', [293, 1256, 375, 1266], 0.9975457],
                 ['MOOC Certificate', [70, 1305, 176, 1320], 1.0],
                 ['Course name', [45, 1339, 108, 1352], 1.0],
                 ['MOOC Issue Date Credential ID Credential URL', [239, 1339, 539, 1352], 0.99883616],
                 ['Guided Tour of Machine Learning in Fi- Coursera May 2019 BRTXJCF7RMMG https://www.coursera.org/account/', [45, 1358, 609, 1371], 0.98932445],
                 ['nance', [45, 1369, 73, 1382], 1.0],
                 ['accomplishments/verify/', [462, 1369, 568, 1382], 0.9911721],
                 ['BRTXJCF7RMMG', [462, 1380, 550, 1394], 0.9920175],
                 ['Python and Statistics for Financial Analysis Coursera May 2019 VJ35JF8GP69H https://www.coursera.org/account/', [45, 1404, 609, 1417], 0.98262644],
                 ['accomplishments/verify/', [462, 1415, 568, 1429], 0.9933128],
                 ['VJ35JF8GP69H', [462, 1426, 535, 1439], 0.921226],
                 ['IBM Blockchain Foundation for Develop- Coursera April 2019 UK7AJAFWVLE5 https://www.coursera.org/account/', [45, 1445, 609, 1459], 0.9455659],
                 ['ers', [45, 1457, 61, 1470], 0.9998599], ['accomplishments/verify/', [462, 1457, 568, 1470], 0.9659163],
                 ['UK7AJAFWVLE5', [462, 1468, 548, 1481], 0.7681741],
                 ['Practical Time Series Analysis Coursera April 2019 9XQQYFJF2988', [45, 1492, 435, 1505], 0.9962611],
                 ['accomplishments/', [462, 1503, 540, 1517], 0.8179289],
                 ['Introduction to Supply Chain Finance & Coursera March 2019 R7K3SBKG6EBL', [45, 1533, 442, 1547], 0.99779874],
                 ['Blockchain Technology', [45, 1545, 150, 1558], 0.99995655]]]
    for input in examples:
        r =en_get_edu_block(model, input, params)
        import json
        print(json.dumps(
            r,
            sort_keys=True,
            indent=4,
            separators=(',', ': ')
        ))
