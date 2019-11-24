from hireme.pdf2info import pdf2json

from hireme.inference import EnHiremeModel, VnHiremeModel
from hireme.config import VnConfig, EnConfig
from hireme.extractors.info.enhance_predict import get_info_model
from hireme.extractors.edu.enhance_predict import get_edu_model
from hireme.extractors.exp.enhance_predict import get_exp_model


if __name__ == '__main__':

    en_graph_model = EnHiremeModel(default_en_embedding_path ="embedding/GoogleNews-vectors-negative300.bin", \
                                 default_vn_embedding_path = "embedding/baomoi.window2.vn.model.bin", \
                                 default_model_path = "informationExt/hireme/data/en_grouping_output/export/best_value_exporter",
                                 default_class_path = "informationExt/hireme/data/en_classes_sum.json",
                                 config=EnConfig()
                                 )

    vn_graph_model = VnHiremeModel(default_en_embedding_path="embedding/GoogleNews-vectors-negative300.bin", \
                                 default_vn_embedding_path="embedding/baomoi.window2.vn.model.magnitude", \
                                 default_model_path="informationExt/hireme/data/vn_grouping_output/export/best_value_exporter",
                                 default_class_path="informationExt/hireme/data/vn_classes_sum.json",
                                 config=VnConfig()
                                 )

    en_info_model, en_info_params = get_info_model()
    en_edu_model, en_edu_params = get_edu_model()
    en_exp_model, en_exp_params = get_exp_model()


    tag = pdf2json((en_graph_model, vn_graph_model),
                   ((en_info_model, en_info_params), ()),
                   ((en_edu_model, en_edu_params),()),
                   ((en_exp_model, en_exp_params),()), "test/CV_K_TO_N_TR_NG_HU_NH_V_N_H_NG_1570356416.pdf")

    print(tag['type'])
    del tag['type']

    for t in tag:
        print("+" * 10 + t + "+" * 10)
        for v in tag[t]:
            print(v[0])
    print(tag.get('extractor'))