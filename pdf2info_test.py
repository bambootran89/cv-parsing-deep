#!/usr/bin/env python
# coding: utf-8

from hireme.inference import EnHiremeModel, VnHiremeModel
from hireme.config import VnConfig, EnConfig

from hireme.en_extractors.info.enhance_predict import en_get_info_model
from hireme.en_extractors.edu.enhance_predict import en_get_edu_model
from hireme.en_extractors.exp.enhance_predict import en_get_exp_model
import json
if __name__ == '__main__':

    en_graph_model = EnHiremeModel(default_en_embedding_path = "embedding/GoogleNews-vectors-negative300.bin",
                                   default_vn_embedding_path = "embedding/baomoi.window2.vn.model.magnitude",
                                   default_model_path = "informationExt/hireme/data/en_grouping_output/export/best_value_exporter",
                                default_class_path = "informationExt/hireme/data/en_classes_sum.json",
                                config=EnConfig())

    vn_graph_model = VnHiremeModel(default_en_embedding_path="embedding/GoogleNews-vectors-negative300.bin",
                                   default_vn_embedding_path="embedding/baomoi.window2.vn.model.magnitude",
                                   default_model_path="informationExt/hireme/data/vn_grouping_output/export/best_value_exporter",
                                default_class_path="informationExt/hireme/data/vn_classes_sum.json",
                                config=VnConfig())

    en_info_model, en_info_params = en_get_info_model()
    en_edu_model, en_edu_params = en_get_edu_model()
    en_exp_model, en_exp_params = en_get_exp_model()

    import glob
    from hireme.pdf2info import pdf2json
    english = []
    dict_f = {"tag_info":open('info.txt', 'w'),
             "tag_edu":open('edu.txt', 'w'),
             "tag_skill":open('skill.txt', 'w'),
             "tag_exp":open('exp.txt', 'w')}

    for cv in sorted(glob.glob("new_cvs/*/*/*pdf")):
        print(cv)
        tag = pdf2json((en_graph_model, vn_graph_model),
                       ((en_info_model, en_info_params), ()),
                       ((en_edu_model, en_edu_params),()),
                       ((en_exp_model, en_exp_params),()),cv)

        for t in tag:
            print("+"*10 + t + "+"*10)
            if t=='extractor':
                for key in tag['extractor']:
                    print(json.dumps(
                        tag['extractor'][key],
                        sort_keys=True,
                        indent=4,
                        separators=(',', ': ')
                    ))
                continue
            elif t=='type':
                continue

            dict_f[t].writelines('VIMENTOR.COM\n')
            for v in tag[t]:
                print(v[0])
                dict_f[t].writelines(v[0]+'\n')

        print("-"*20)

    for key in dict_f:
        dict_f[key].close()