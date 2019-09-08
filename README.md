install: pdfminer at pdfminer
python3 setup.py install

install: hireme at informationExt
python3 setup.py install

To test run main.py
python3 main.py


how to use my model  

-------------------------------------------------------------------------------------------------------------

from pdf2info import pdf2json

from hireme.inference import HiremeModel

from hireme.config import VnConfig, EnConfig

if __name__ == '__main__':

    en_graph_model = HiremeModel(default_en_embedding_path ="embedding/GoogleNews-vectors-negative300.bin", \
                                 default_vn_embedding_path = "embedding/baomoi.window2.vn.model.bin", \
                                 default_model_path = "en_output/export/best_value_exporter",
                                 default_class_path = "informationExt/hireme/data/en_classes_sum.json",
                                 config=EnConfig()
                                 )
    vn_graph_model = HiremeModel(default_en_embedding_path="embedding/GoogleNews-vectors-negative300.bin", \
                                 default_vn_embedding_path="embedding/baomoi.window2.vn.model.bin", \
                                 default_model_path="vn_output/export/best_value_exporter",
                                 default_class_path="informationExt/hireme/data/vn_classes_sum.json",
                                 config=VnConfig()
                                 )

    tag = pdf2json(en_graph_model, vn_graph_model ,"./test_sample/A10.pdf")
    print("tag", tag)
    print("-" * 200)