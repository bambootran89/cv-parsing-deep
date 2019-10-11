from hireme.pdf2info import pdf2json

from hireme.inference import EnHiremeModel, VnHiremeModel
from hireme.config import VnConfig, EnConfig
if __name__ == '__main__':

    en_graph_model = EnHiremeModel(default_en_embedding_path ="embedding/GoogleNews-vectors-negative300.bin", \
                                 default_vn_embedding_path = "embedding/baomoi.window2.vn.model.bin", \
                                 default_model_path = "informationExt/hireme/data/en_output/export/best_value_exporter",
                                 default_class_path = "informationExt/hireme/data/en_classes_sum.json",
                                 config=EnConfig()
                                 )
    vn_graph_model = VnHiremeModel(default_en_embedding_path="embedding/GoogleNews-vectors-negative300.bin", \
                                 default_vn_embedding_path="embedding/baomoi.window2.vn.model.bin", \
                                 default_model_path="informationExt/hireme/data/vn_output/export/best_value_exporter",
                                 default_class_path="informationExt/hireme/data/vn_classes_sum.json",
                                 config=VnConfig()
                                 )

    tag = pdf2json(en_graph_model, vn_graph_model ,"cvs_need_check/english/Full_Stack_Developer_1569058696.pdf")
    for t in tag:
        print("+" * 10 + t + "+" * 10)
        for v in tag[t]:
            print(v[0])