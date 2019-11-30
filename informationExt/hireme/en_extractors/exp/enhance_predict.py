from hireme.en_extractors.exp.custom_config import get_params
import os
from hireme.en_extractors.exp.tag_model import TaggerModel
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

    examples = [[['compliance and correcting systemic issues in collaboration with business', [21, 234, 366, 250], 0.9944035], ['Work History', [21, 327, 102, 339], 0.9998979], ['Safety and compliance', [416, 327, 525, 342], 0.99022394], ['CANDLE DAY SPA LLC - Management Intern', [21, 350, 253, 366], 0.99998003], ['Conflict resolution', [416, 343, 507, 359], 0.98942214], ['Frederick, MD United States', [21, 367, 161, 382], 0.9999502], ['01/2015 - Current', [21, 383, 103, 398], 0.9999224], ['Human resources knowledge', [416, 375, 558, 391], 0.98441285], ['Meeting preparation', [416, 391, 517, 406], 0.9632825], ['Recruited, hired and trained all staff, providing direct supervision,', [59, 402, 376, 417], 0.99998486], ['ongoing staff development and continuing education to employees', [59, 418, 378, 434], 0.99999774], ['Monitored service capabilities and collaborated cross-functionally to', [59, 434, 384, 449], 0.99997485], ['ensure needs were met and escalated issues were resolved', [59, 451, 337, 466], 0.9999996], ['Coordinated weekly meetings for internal and external groups,', [59, 466, 359, 482], 0.99989134], ['including teleconferences and videoconferences, interacting with all', [59, 483, 381, 498], 0.94554627], ['levels of management', [59, 498, 165, 514], 0.90762943], ['Oversaw periodic safety inspections, patrol service and immediate', [59, 515, 375, 530], 0.96608263], ['response to all safety-security situations', [59, 531, 250, 546], 0.9937217], ['Employed effective time management when dealing with', [59, 547, 332, 562], 0.99158424], ['coordination and accountability around personnel and security assets', [59, 563, 390, 578], 0.999711], ['Directed, provided guidance, and monitored the performance of less Management', [59, 577, 471, 595], 0.998705], ['experienced support engineers and in-house operational personnel Online (2019) Emphasis: Operation', [59, 593, 571, 610], 0.9997338], ['supporting customer deployment and operations', [59, 612, 294, 627], 0.9999839], ['Management & Organization (OMO)', [403, 609, 580, 625], 0.99999315], ['Charged with staffing, performance management, and reviews, Operation Strategy (OS)', [59, 625, 520, 643], 0.99971217], ['coaching, mentoring, salary development, and budget allocations Decision Making in Operations Management', [59, 642, 618, 659], 0.9999373], ['Maintained communication with management regarding the status of', [59, 659, 390, 675], 0.9995812], ['(DMOM) Product & Service Management', [403, 657, 602, 673], 0.99999505], ['assigned responsibilities', [59, 676, 178, 691], 0.9998264], ['(PSM) Operation & Supply Chain', [403, 674, 564, 689], 0.9999986], ['Management (OSCM) Inventory', [403, 690, 559, 705], 0.9999553], ['Kwang Sung Polymer TLD - HRIS Specialist', [21, 713, 244, 728], 0.9997977], ['Management (IM) Operation Scheduling', [403, 706, 597, 721], 0.99986684], ['2001 Rose St, California base', [21, 730, 158, 745], 0.999902], ['(OS) Management of Quality (MQ) Facilities', [403, 722, 615, 737], 0.9997953], ['01/2009 - 01/2014', [21, 745, 103, 761], 0.99704385], ['Planning & Management', [403, 738, 527, 753], 0.9997958], ['Coordinated implementation of people-related services, policies, and', [59, 765, 387, 780], 0.99997693], ['programs through departmental staff', [59, 781, 238, 796], 0.99985474], ['Planned, monitored and appraised employee work results by training', [59, 797, 391, 812], 0.9996672], ['managers to coach and discipline employees', [59, 813, 272, 829], 0.99632436], ['Improved office efficiency by effectively managing internal Management', [59, 835, 471, 850], 0.91545814], ['communications and correspondence', [59, 851, 238, 866], 0.99124724], ['Online (2003) Emphasis on Human', [403, 851, 571, 866], 0.980479], ['Designed and introduced leadership development, coaching, and Resources (HR) Administration, Project', [59, 867, 592, 882], 0.9802852], ['team management model, resulting in a promotion of employees into Management, (APM) Managerial Economics', [59, 883, 616, 898], 0.9923456], ['increased levels of responsibility', [59, 899, 216, 915], 0.9941865], [',(ME) Strategic Planning, ( SP ) Production', [403, 899, 609, 915], 0.998174], ['Recruited, hired and trained all staff, providing direct supervision, Managerial ( PM) Operations Management', [59, 915, 612, 930], 0.9917347], ['ongoing staff development and continuing education to employees', [59, 932, 378, 947], 0.99895865], ['(& Management Information Systems (MIS)', [403, 932, 615, 947], 0.9821589], ['Implemented employee engagement and development activities,', [59, 947, 367, 963], 0.9999589], ['presentations and training to maximize productivity and, the', [59, 964, 350, 979], 0.99987155], ['workforce', [59, 979, 111, 995], 0.99903786], ['Executed integrated recruiting campaign across multiple media', [59, 996, 361, 1011], 0.9998994], ['channels', [59, 1012, 104, 1027], 0.99993074], ['Supported executive decision-making by reporting on metrics and', [59, 1028, 374, 1043], 0.999996], ['recommending actionable improvements', [59, 1044, 256, 1059], 0.99999386], ['Worked with HR management to devise and update policies based', [59, 1060, 377, 1076], 0.99994755], ['on changing the industry and social trends', [59, 1076, 263, 1091], 0.9950565], ['Lotte Mark Vietnam LLC - HRIS Administrator', [21, 1108, 256, 1124], 0.99976355], ['Saigon City, Vietnam', [21, 1125, 124, 1140], 0.99854547], ['01/2007 - 01/2009', [21, 1140, 103, 1156], 0.999173], ['Communicated with customers daily to request information and', [59, 1160, 365, 1175], 0.99999046], ['ensure completion of paperwork', [59, 1176, 216, 1192], 0.9999922], ['Maintained and repaired facilities, equipment and tools to ensure', [59, 1192, 369, 1207], 0.99999386], ['operational readiness, safety ,and cleanliness', [59, 1208, 274, 1224], 0.99999964], ['Charged with staffing, performance management, and reviews,', [59, 1224, 360, 1239], 0.99990803], ['coaching, mentoring, salary development and budget allocations', [59, 1241, 367, 1256], 0.99999875], ['Facilitated training for associates through daily coaching and regular', [59, 1256, 386, 1272], 0.9998793], ['business partnerships and performance appraisals', [59, 1273, 299, 1288], 0.9999966], ['Provided effective resolutions to issues and escalated problems with', [59, 1289, 384, 1304], 0.9999997], ['knowledgeable support and quality service', [59, 1305, 266, 1320], 0.99998665], ['Organized projects by delegating tasks to appropriate personnel and', [59, 1321, 384, 1336], 0.99999934], ['overseeing quality control duties', [59, 1337, 217, 1353], 0.9999999]]]

    for input in examples:
        r = en_get_exp_block(model, input, params)
        print(json.dumps(
            r,
            sort_keys=True,
            indent=4,
            separators=(',', ': ')
        ))
