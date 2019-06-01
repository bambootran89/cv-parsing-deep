__author__ = 'bamboo'
from graphcnn.model.graph_utils import Graph
import tensorflow as tf
import numpy as np
import json
from graphcnn.config import PassportConfig

def save_to_tfrecord(emb_v, v, adj, lb_key, lb_value, mark_key, mark_value, mark_key_focus, mark_value_focus,
                     output_filename):
    def float_feature(value):
        return tf.train.Feature(float_list=tf.train.FloatList(value=value))

    def int64_feature(value):
        return tf.train.Feature(int64_list=tf.train.Int64List(value=value))

    with tf.python_io.TFRecordWriter(output_filename) as writer:
        feature_dict = {
            'emb_v': float_feature(emb_v.flatten()),
            'emb_v_s': int64_feature(np.array(emb_v).shape),
            'v': float_feature(v.flatten()),
            'v_s': int64_feature(np.array(v).shape),
            'adj': float_feature(adj.flatten()),
            'adj_s': int64_feature(np.array(adj).shape),
            'lb_key': float_feature(lb_key.flatten()),
            'lb_key_s': int64_feature(np.array(lb_key).shape),
            'lb_value': float_feature(lb_value.flatten()),
            'lb_value_s': int64_feature(np.array(lb_value).shape),
            'mark_key': float_feature(mark_key.flatten()),
            'mark_key_s': int64_feature(np.array(mark_key).shape),
            'mark_value': float_feature(mark_value.flatten()),
            'mark_value_s': int64_feature(np.array(mark_value).shape),
            'mark_key_focus': float_feature(mark_key_focus.flatten()),
            'mark_key_focus_s': int64_feature(np.array(mark_key_focus).shape),
            'mark_value_focus': float_feature(mark_value_focus.flatten()),
            'mark_value_focus_s': int64_feature(np.array(mark_value_focus).shape),
        }
        example = tf.train.Example(features=tf.train.Features(feature=feature_dict))
        writer.write(example.SerializeToString())


class DataAccessor(object):
    def __init__(self, path_list_train, path_list_val, path_list_classes, config=PassportConfig(),*args, **kwargs):
        self.io_object = None
        self.dataset = None
        self.datasets = {"train": path_list_train, "val": path_list_val,
                         "classes": path_list_classes}
        self.dataset_train = None
        self.dataset_test = None
        self.corpus = None
        self.num_features = None

        self.classes_key = None
        self.classes_value = None

        self.mark_value = None
        self.mark_key = None

        self.mark_key_focus = None
        self.mark_value_focus = None
        self.config = config



    def load(self, *args, **kwargs):
        """ Function to load dataset using io object and dataset information

        :param dataset_info: dataset saved information
        :param args: additional loading arguments
        :param kwargs: additional loading arguments in key-value format
        :return: loaded dataset in binary form
        """
        if self.datasets['train']:
            with open(self.datasets["train"]) as f:
                self.dataset_train = json.load(f)

        if self.datasets['val']:
            with open(self.datasets["val"]) as f:
                self.dataset_test = json.load(f)


        with open(self.datasets["classes"]) as f:
            classes = json.load(f)
            

            self.classes_value = [classes[0]] + [cl for cl in classes if "value" in cl]# + [classes[-1]]
            self.classes_key = [classes[0]] + [cl for cl in classes if "key" in cl]# + [classes[-1]]

            self.mark_key = [1] * len(self.classes_key)
            self.mark_key[0] = self.mark_key[-1] = 0
            self.mark_value = [1] * len(self.classes_value)
            self.mark_value[0] = self.mark_value[-1] = 0

            self.mark_key_focus = None
            self.mark_value_focus = [1 if ("name" in cl\
                                           or "tel" in cl\
                                           or "email" in cl\
                                           or "current-position" in cl\
                                           or "address" in cl\
                                           or "edu-major" in cl\
                                           or "acadamic-degree" in cl\
                                           or "edu-shool" in cl\
                                           or "skill" in cl) else 0 for cl in self.classes_value]

            self.mark_key_focus = [1 if ("name" in cl\
                                         or "tel" in cl\
                                         or "email" in cl \
                                         or "current-position" in cl \
                                         or "address" in cl \
                                         or "edu-major" in cl \
                                         or "acadamic-degree" in cl \
                                         or "edu-shool" in cl \
                                         or "skill" in cl) else 0 for cl in self.classes_key]


    def preprocess(self, tokenizer, *arg, **kwargs):
        """ Function to preprocess dataset/input into a standard that algorithm can process

        :param dataset_info: information of the dataset that needs preprocessing
        :param arg: additional arguments
        :param kwargs: additional arguments in form of key-value
        :return: pre-processed data ready to pass into algorithm
        """
        trainset = None
        testset  = None
        self.num_features = -1
        if self.dataset_train:
            trainset, self.num_features = self._get_graph_mats(self.dataset_train, tokenizer)
        if self.dataset_test:
            testset, self.num_features = self._get_graph_mats(self.dataset_test, tokenizer)
        return trainset, testset, self.corpus, self.classes_key, self.classes_value, self.num_features

    def _get_graph_mats(self, dataset, tokenizer):

        tfrecord_files = []

        import os

        directory = 'cache/'

        if not os.path.exists(directory):
            os.makedirs(directory)

        for i, data in enumerate(dataset):
            name = data.pop('name')
            if self.config.mode_debug:
                print('+++++++++++++++++++++++++++++++++++++++++++++', name)

            tfrecord_file = directory + name + ".tfrecord"
            tfrecord_files.append(tfrecord_file)

            label_key = []
            label_value = []

            mark_key = []
            mark_value = []
            mark_key_focus = []
            mark_value_focus = []

            V = []
            embedding_V = []

            if os.path.exists(tfrecord_file):
                print("cached! continue next file")
                num_feature = np.load(directory + "num_feature.npy")
                continue

            g = Graph(data, None)

            max_x = max(n.x + n.w for n in g.nodes)
            max_y = max(n.y + n.h for n in g.nodes)
            
            for n in g.nodes:
                vertex_type = 3

                if n in g.text_lines:
                    vertex_type = 0
                    lb = data[n.name]['label']
                    if not self.config.mode_debug and lb != 'None':
                        # print row and column to debug
                        cell = n.parent
                        print(n.get_text(), lb, cell)
                        print('left: ', [l.get_text() for l in n.lefts])
                        print('right: ', [l.get_text() for l in n.rights])
                        print('top: ', [l.get_text() for l in n.tops])
                        print('bottoms', [l.get_text() for l in n.bottoms])
                        if cell:
                            row = cell.row
                            col = cell.col
                            if row:
                                print('row: ', [c.get_text()
                                              for c in row.cell_list])
                            if col:
                                print('col: ', [c.get_text()
                                           for c in col.cell_list])
                        print('-----------------------------------------')
                elif n in g.table_cells:
                    vertex_type = 1
                    lb = 'tablecell'
                elif n in g.cols:
                    vertex_type = 2
                    lb = 'None'
                elif n in g.rows:
                    vertex_type = 3
                    lb = 'None'

                V.append(get_vertex_features(
                    n, max_x, max_y, vertex_type))

                embedding_V.append(get_vertex_tfidf(n, tokenizer))

                if "None" == lb or "tablecell" == lb:
                    index_key = self.classes_key.index(lb)
                    index_value = self.classes_value.index(lb)
                else:
                
                    if "key" in lb and 'value' not in lb:
                        try:
                            index_key = self.classes_key.index(lb)
                        except:
                            index_value= self.classes_value.index("None")
                            if self.config.mode_debug:
                                print("---RELABLE---",lb,"---TO---None---")
                        index_value = self.classes_value.index("None")
                    elif "key" not in lb and 'value' in lb:
                        index_key = self.classes_key.index("None")
                        try:
                            index_value = self.classes_value.index(lb)
                        except:
                            index_value = self.classes_value.index("None")
                            if self.config.mode_debug:
                                print("---RELABLE----",lb,"---TO---None---")
                    else:
                        lb = lb.split("-")[-1]
                        try:                        
                            index_value = self.classes_value.index("value-"+lb)
                            try:
                                index_key = self.classes_key.index("key-"+lb)
                            except:
                                index_key = self.classes_key.index("key_master-"+lb)
                            if self.config.mode_debug:
                                print("pass here!")
                        except:
                            index_value = self.classes_value.index("None")
                            index_key = self.classes_key.index("None")
                            if self.config.mode_debug:
                                print("+++RELABEL+++",lb, "+++TO+++None+++")

                mark_key.append(self.mark_key[index_key])
                mark_value.append(self.mark_value[index_value])
                mark_key_focus.append(self.mark_key_focus[index_key])
                mark_value_focus.append(self.mark_value_focus[index_value])

                label_key.append(index_key)
                label_value.append(index_value)

            label_key = np.array(label_key, dtype=np.float)
            label_value = np.array(label_value, dtype=np.float)
            mark_key = np.array(mark_key, dtype=np.float)
            mark_value = np.array(mark_value, dtype=np.float)
            mark_key_focus = np.array(mark_key_focus, dtype=np.float)
            mark_value_focus = np.array(mark_value_focus, dtype=np.float)

            V = np.array(V)
            embedding_V = np.array(embedding_V)

            np.save(directory + "num_feature.npy", len(V[0]))

            num_feature = len(V[0])

            save_to_tfrecord(embedding_V, V, g.adj, label_key, label_value, mark_key, mark_value, mark_key_focus,
                             mark_value_focus, tfrecord_file)

        return tfrecord_files, num_feature


class InputDataAccessor(object):
    def __init__(self, class_path, config=PassportConfig()):
        self.io_object = None

        self.classes_key = None
        self.classes_value = None
        self.load(class_path)
        self.config = config

    def load(self, class_path):
        """ Function to load dataset using io object and dataset information

        :param dataset_info: dataset saved information
        :param args: additional loading arguments
        :param kwargs: additional loading arguments in key-value format
        :return: loaded dataset in binary form
        """
        with open(class_path) as f:
            classes = json.load(f)

            self.classes_value = [classes[0]] + [cl for cl in classes if "value" in cl]  # + [classes[-1]]
            self.classes_key = [classes[0]] + [cl for cl in classes if "key" in cl]  # + [classes[-1]]


    def preprocess(self, tokenizer, json_input, *arg, **kwargs):
        """ Function to preprocess dataset/input into a standard that algorithm can process

        :param dataset_info: information of the dataset that needs preprocessing
        :param arg: additional arguments
        :param kwargs: additional arguments in form of key-value
        :return: pre-processed data ready to pass into algorithm
        """

        if json_input:
            graph_data = self._get_graph_mats(json_input, tokenizer)

        return graph_data

    def _get_graph_mats(self, json_input, tokenizer):

        if not isinstance(json_input, dict):
            with open(json_input) as f:
                data = json.load(f)
        else:
            data = json_input

        V = []
        embedding_V = []

        g = Graph(data, None)

        max_x = max(n.x + n.w for n in g.nodes)
        max_y = max(n.y + n.h for n in g.nodes)

        for n in g.nodes:
            vertex_type = 3
            if n in g.text_lines:
                vertex_type = 0
                # print row and column to debug
                if self.config.mode_debug:
                    cell = n.parent
                    print(n.get_text(), cell)
                    print('left: ', [l.get_text() for l in n.lefts])
                    print('right: ', [l.get_text() for l in n.rights])
                    print('top: ', [l.get_text() for l in n.tops])
                    print('bottoms', [l.get_text() for l in n.bottoms])
                    if cell:
                        row = cell.row
                        col = cell.col
                        if row:
                            print('row: ', [c.get_text()
                                            for c in row.cell_list])
                        if col:
                            print('col: ', [c.get_text()
                                            for c in col.cell_list])
                    print('-----------------------------------------')

            elif n in g.table_cells:
                vertex_type = 1

            elif n in g.cols:
                vertex_type = 2

            elif n in g.rows:
                vertex_type = 3

            V.append(get_vertex_features(n, max_x, max_y, vertex_type))

            embedding_V.append(get_vertex_tfidf(n, tokenizer))

        V = np.array(V)
        embedding_V = np.array(embedding_V)

        return embedding_V, V, np.array(g.adj), g

def _is_date(text):
    import pandas as pd
    try:
        pd.to_datetime(text)
        return True
    except:
        return False

def _is_number(text):
    import re
    text = re.sub("[.,]", "", re.sub(" ", "", text))
    try:
        int(text)
    except:
        return False
    return True

def _is_contain_number(text):
    import re
    text = re.sub("[.,]", "", re.sub(" ", "", text))
    if re.search("\d{2,}", text):
        return True
    else:
        return False

def _is_capital(text):
    import re
    text = re.sub(" ", "", text)
    return all(map(str.isupper, text))

def _is_capital_in_fist_leter(text):
    text = "".join(map(lambda x: x[0], [t for t in text.split(" ") if len(t) > 0] ))
    return all(map(str.isupper, text))

def get_vertex_features(vertex, max_x, max_y, vertex_type=0):
    features = []
    try:
        text = vertex.get_text()
    except:
        text = "TABLE"

    if True:
        hand_features = np.array([
                _is_date(text), \
                _is_number(text),\
                _is_capital(text),\
                _is_capital_in_fist_leter(text), \
                _is_contain_number(text),\
            ]).astype(float)

        features.append(hand_features)

    #this bit indicate if a node is a text line
    #textline_fea = np.array([vertex_type == 0]).astype(float)
    #features.append(textline_fea)
    #loc_fea = np.array([vertex.x / max_x, vertex.y / max_y, vertex.w / max_x, vertex.h / max_y])
    #features.append(loc_fea)

    return np.concatenate(features)

def get_vertex_tfidf(vertex, tokenizer):
    try:
        text = vertex.get_text()
    except:
        text = "TABLE"
    vec = tokenizer.texts_to_sequences([text]).flatten()
    return vec






