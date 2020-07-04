from hireme.pdf2info import pdf2json

from hireme.inference import EnHiremeModel, VnHiremeModel
from hireme.config import VnConfig, EnConfig
from hireme.en_extractors.info.enhance_predict import en_get_info_model
from hireme.en_extractors.edu.enhance_predict import en_get_edu_model
from hireme.en_extractors.exp.enhance_predict import en_get_exp_model
from hireme.vn_extractors.info.enhance_predict import vn_get_info_model
from hireme.vn_extractors.edu.enhance_predict import vn_get_edu_model
from hireme.vn_extractors.exp.enhance_predict import vn_get_exp_model
import json

if __name__ == '__main__':

    en_graph_model = EnHiremeModel(default_en_embedding_path="embedding/GoogleNews-vectors-negative300.magnitude", \
                                   default_vn_embedding_path="embedding/baomoi.window2.vn.model.magnitude", \
                                   default_model_path="informationExt/hireme/data/en_grouping_output/export/best_value_exporter",
                                   default_class_path="informationExt/hireme/data/en_classes_sum.json",
                                   config=EnConfig()
                                   )

    vn_graph_model = VnHiremeModel(default_en_embedding_path="embedding/GoogleNews-vectors-negative300.magnitude", \
                                   default_vn_embedding_path="embedding/baomoi.window2.vn.model.magnitude", \
                                   default_model_path="informationExt/hireme/data/vn_grouping_output/export/best_value_exporter",
                                   default_class_path="informationExt/hireme/data/vn_classes_sum.json",
                                   config=VnConfig()
                                   )

    en_info_model, en_info_params = en_get_info_model("informationExt/hireme/en_extractors/data/model/info/models")
    en_edu_model, en_edu_params = en_get_edu_model("informationExt/hireme/en_extractors/data/model/edu/models")
    en_exp_model, en_exp_params = en_get_exp_model("informationExt/hireme/en_extractors/data/model/exp/models")

    vn_embedding = "embedding/baomoi.window2.vn.model.magnitude"
    vn_info_model, vn_info_params = vn_get_info_model("informationExt/hireme/vn_extractors/data/model/info/models",
                                                      embedding=vn_embedding)
    vn_edu_model, vn_edu_params = vn_get_edu_model("informationExt/hireme/vn_extractors/data/model/edu/models",
                                                   embedding=vn_embedding)
    vn_exp_model, vn_exp_params = vn_get_exp_model("informationExt/hireme/vn_extractors/data/model/exp/models",
                                                   embedding=vn_embedding)

    for f in ["test/0.pdf", "test/1.pdf"]:
        print("parsing: ", f)

        tag = pdf2json((en_graph_model, vn_graph_model),
                       ((en_info_model, en_info_params), (vn_info_model, vn_info_params)),
                       ((en_edu_model, en_edu_params), (vn_edu_model, vn_edu_params)),
                       ((en_exp_model, en_exp_params), (vn_exp_model, vn_exp_params)),
                       f)

        print(tag['type'])
        del tag['type']

        for t in tag:
            print("+" * 10 + t + "+" * 10)
            for v in tag[t]:
                print(v[0])
        r = tag.get('extractor')
        print(json.dumps(
            r,
            sort_keys=True,
            indent=4,
            separators=(',', ': '),
            ensure_ascii=False
        ))

        r = tag.get('requested_format')
        print(json.dumps(
            r,
            sort_keys=True,
            indent=4,
            separators=(',', ': '),
            ensure_ascii=False
        ))
