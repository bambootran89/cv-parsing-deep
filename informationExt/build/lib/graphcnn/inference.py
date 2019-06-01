# -*- coding: utf-8 -*-
import tensorflow as tf
from graphcnn.model.graph_cnn import get_key_value_model
from graphcnn.data_accessor import InputDataAccessor
import os
import numpy as np
from sklearn.externals import joblib
import argparse

from graphcnn.config import PassportConfig
from graphcnn.model.tokenization import Tokenizer

tf.logging.set_verbosity(tf.logging.DEBUG)
parser = argparse.ArgumentParser()

# get arguments
def get_config():
    config, unparsed = parser.parse_known_args()
    return config


data_arg = parser.add_argument_group('Data')
data_arg.add_argument('--json_path', type=str, default=None, help="json label dataset directory")
config = get_config()


class GraphCnnModel(object):
    def __init__(self, class_path=None, model_path=None, tfidf_path = None, num_feature_path=None,is_training=False,
                 config=PassportConfig()):

        default_model_path = config.default_model_path
        default_class_path = config.default_class_path
        default_tfidf_path = config.default_tfidf_path
        default_num_feature_path = config.default_num_feature_path
        self.output_key = None
        self.output_value = None
        self.sess = None
        self.v = None
        self.adj = None
        self.input_text = None
        self.config = config

        self.current_file_path = os.path.realpath(__file__)
        self.current_dir = os.path.dirname(self.current_file_path)
        if model_path is None:
            self.model_path = os.path.join(self.current_dir, default_model_path)
        else:
            self.model_path = model_path

        if class_path is None:
            class_path = os.path.join(self.current_dir, default_class_path)
        if tfidf_path is None:
            tfidf_path = os.path.join(self.current_dir, default_tfidf_path)
        if num_feature_path is None:
            num_feature_path = os.path.join(self.current_dir, default_num_feature_path)

        # tf.reset_default_graph()
        self.g = tf.Graph()

        self.is_training = is_training
        self.global_step = None
        self.input_data_accessor = InputDataAccessor(class_path)
        self.tokenizer = joblib.load(tfidf_path)
        self.num_feature = np.load(num_feature_path)

        self.classes_value = self.input_data_accessor.classes_value
        self.classes_key = self.input_data_accessor.classes_key
        self.load_model()


    def load_model(self):
        """
        Load model
        :return: None
        """

        with self.g.as_default():
            self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True), graph=self.g)
            with self.sess.as_default():

                self.v = tf.placeholder(dtype=tf.float32, shape=[None, None, self.num_feature],
                                           name='input_vertices')

                self.adj = tf.placeholder(dtype=tf.float32, shape=[None, None, self.config.egde, None], name='input_adj')

                self.input_text = tf.placeholder(dtype=tf.float32, shape=[None, None, self.config.max_features],
                                               name='input_emb_vertices')

                self.global_step = tf.Variable(0, name='global_step', trainable=False,dtype=tf.int64)


                self.output_key, self.output_value = get_key_value_model(self.v,
                                                                         self.adj,
                                                                         self.input_text,
                                                                         tf.constant(self.is_training, tf.bool),
                                                                         len(self.classes_key),
                                                                         len(self.classes_value),
                                                                         self.model_path,
                                                                         self.global_step,
                                                                         sess=self.sess,
                                                                         )


    def predict(self, json_input):
        with self.g.as_default():
            with self.sess.as_default():
                input_text, v, adj, graph = self.input_data_accessor.preprocess(self.tokenizer, json_input)

                v = np.expand_dims(v,0)
                input_text = np.expand_dims(input_text, 0)
                adj = np.expand_dims(adj,0)

                value,key = self.sess.run([self.output_value, self.output_key],
                                           feed_dict={self.v: v,
                                                      self.input_text: input_text,
                                                      self.adj: adj})



                #print(key)

                #value = "0  0  0  0  5  0  6  0  9  0  4  0 11  0  2  0 10  0 12  0  1  0  7  0 3  0  8  0  0".split(" ")
                #value = [int(i.strip()) for i in value if len(i.strip()) >0]
                return self.post_process(graph, self.classes_key,key[0]), self.post_process(graph,self.classes_value,value[0])

        return None, None


    def post_process(self, graph, name_class, pred):
        assigned_keys = []
        data = []

        confidences = []
        for prob in pred:
            ps = np.exp(prob)
            ps = ps / np.sum(ps)
            confidences.append(np.max(ps))
        pred = np.argmax(np.squeeze(pred), axis=1)

        for i, lb in enumerate(pred):
            if confidences[i] < self.config.threshold_confidence_score:
                continue
            try:
                name_class[lb]
            except:
                continue

            if name_class[lb] == 'None' or name_class[lb] == 'tablecell':
                continue

            if name_class[lb] in assigned_keys:
                for field in data:
                    if name_class[lb] == field['name']:
                        if hasattr(graph.nodes[i], "get_text"):
                            field['value'] += [graph.nodes[i].get_text()]
                        else:
                            field['value'] += []

                        if hasattr(graph.nodes[i], "name"):
                            field['line'] += [graph.nodes[i].name]
                        else:
                            field['line'] += []
                        x = graph.nodes[i].x
                        y = graph.nodes[i].y
                        w = graph.nodes[i].w
                        h = graph.nodes[i].h

                        field['rect'] += [[y, x, y + h, x + w]]
                        field['graphcnn_confidence'] += [confidences[i]]
            else:
                field = {}
                field['name'] = name_class[lb]
                assigned_keys.append(name_class[lb])
                if hasattr(graph.nodes[i], "get_text"):
                    field['value'] = [graph.nodes[i].get_text()]
                else:
                    field['value'] = None

                if hasattr(graph.nodes[i], "name"):
                    field['line'] = [graph.nodes[i].name]
                else:
                    field['line'] = []
                x = graph.nodes[i].x
                y = graph.nodes[i].y
                w = graph.nodes[i].w
                h = graph.nodes[i].h

                field['rect'] = [[y, x, y + h, x + w]]
                field['graphcnn_confidence'] = [confidences[i]]
                data.append(field)

        return data


if __name__ == '__main__':

    test_sample = {'text_line0': {'location': [103, 17, 442, 50], 'value': 'C  Há N X N C C C VIỆT NAM NAM'}, 'text_line1': {'location': [705, 16, 917, 49], 'value': 'S / F VIETNAM'}, 'text_line2': {'location': [120, 54, 280, 96], 'value': 'HỘ CHIẾU'}, 'text_line3': {'location': [340, 63, 917, 96], 'value': 'Loi Typc / cxte of Cssue'}, 'text_line4': {'location': [121, 87, 260, 121], 'value': 'PASSIORT'}, 'text_line5': {'location': [339, 86, 517, 128], 'value': 'HỘ CHIẾU / PP'}, 'text_line6': {'location': [522, 90, 606, 124], 'value': 'VNM'}, 'text_line7': {'location': [777, 89, 937, 131], 'value': 'A17623524'}, 'text_line8': {'location': [341, 124, 569, 152], 'value': 'Họ và tên / Full name'}, 'text_line9': {'location': [356, 147, 700, 191], 'value': 'DƯƠNG THỊ THÙY MAI'}, 'text_line10': {'location': [340, 178, 588, 211], 'value': 'Quốc tịch / Nationality'}, 'text_line11': {'location': [339, 203, 644, 241], 'value': 'VIỆT NAM / VIETNAMESE'}, 'text_line12': {'location': [340, 241, 606, 275], 'value': 'Ngày sinh / Date of birth'}, 'text_line13': {'location': [632, 238, 917, 271], 'value': 'Số GCM / Peuuuul nambrr'}, 'text_line14': {'location': [357, 270, 553, 310], 'value': '07 / 12 / 1978'}, 'text_line15': {'location': [666, 264, 846, 308], 'value': '012716825'}, 'text_line16': {'location': [341, 301, 497, 331], 'value': 'Giới tính / Sex'}, 'text_line17': {'location': [541, 300, 807, 332], 'value': 'Nơi sinh / Place of birth'}, 'text_line18': {'location': [357, 328, 481, 370], 'value': 'NỮ / F'}, 'text_line19': {'location': [594, 328, 790, 368], 'value': 'THANH HOÁ'}, 'text_line20': {'location': [340, 359, 606, 392], 'value': 'Ngày cấp / Date of issue'}, 'text_line21': {'location': [339, 390, 553, 428], 'value': '00 / 08 / 2005'}, 'text_line22': {'location': [956, 385, 1013, 445], 'value': 'CIy'}, 'text_line23': {'location': [339, 415, 662, 453], 'value': 'Có giá trị đến / Date of expiry'}, 'text_line24': {'location': [357, 446, 553, 486], 'value': '03 / 08 / 2010'}, 'text_line25': {'location': [28, 547, 991, 592], 'value': 'P<VNMDUO<<THI<THU<<<<<<<<<<<<<<<<<<<T<<<<<<<T<<<<<<<<<<<<<<<<<'}, 'text_line26': {'location': [28, 601, 991, 645], 'value': 'A762302705<12502502r0ur0u<--0uuuuuuuuuuuuuuuuuur0uuur0uuuu--00'}}
    graph_model = GraphCnnModel()
    import time
    time1 = time.time()
    for i in range(1):
        key, value = graph_model.predict(test_sample)
    time2 = time.time()
    print((time2-time1)/1)
    print("value",value)
    print("key",key)


