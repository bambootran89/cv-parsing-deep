__author__ = 'bamboo'
from hireme.model.graph_utils import Graph
import tensorflow as tf
import numpy as np
import json
from hireme.config import EnConfig
import unicodedata


def save_to_tfrecord(emb_v, vis_v, seq_l, adj, lb_tag, output_filename):
    def float_feature(value):
        return tf.train.Feature(float_list=tf.train.FloatList(value=value))

    def int64_feature(value):
        return tf.train.Feature(int64_list=tf.train.Int64List(value=value))

    with tf.python_io.TFRecordWriter(output_filename) as writer:
        feature_dict = {
            'emb_v': float_feature(emb_v.flatten()),
            'emb_v_s': int64_feature(np.array(emb_v).shape),
            'vis_v': float_feature(vis_v.flatten()),
            'vis_v_s': int64_feature(np.array(vis_v).shape),
            'seq_l': float_feature(seq_l.flatten()),
            'seq_l_s': int64_feature(np.array(seq_l).shape),
            'adj': float_feature(adj.flatten()),
            'adj_s': int64_feature(np.array(adj).shape),
            'lb_tag': float_feature(lb_tag.flatten()),
            'lb_tag_s': int64_feature(np.array(lb_tag).shape),
        }
        example = tf.train.Example(features=tf.train.Features(feature=feature_dict))
        writer.write(example.SerializeToString())


class DataAccessor(object):
    def __init__(self, path_list_train, path_list_val, path_list_classes, config=EnConfig()):
        self.num_features = -1
        self.tags = None
        self.io_object = None
        self.dataset = None
        self.datasets = {"train": path_list_train, "val": path_list_val,
                         "classes": path_list_classes}
        self.dataset_train = None
        self.dataset_test = None
        self.config = config
        self.load()

    def load(self):
        """ Function to load dataset using io object and dataset information
        :return: loaded dataset in binary form
        """
        if self.datasets['train']:
            with open(self.datasets["train"]) as f:
                self.dataset_train = json.load(f)

        if self.datasets['val']:
            with open(self.datasets["val"]) as f:
                self.dataset_test = json.load(f)

        with open(self.datasets["classes"]) as f:
            data = json.load(f)
            self.tags = data['tags']

    def preprocess(self, embedding):
        """ Function to preprocess dataset/input into a standard that algorithm can process

        :param embedding:
        :return: pre-processed embedding ready to pass into algorithm
        """
        trainset = None
        testset = None
        if self.dataset_train:
            trainset = self._get_graph_mats(self.dataset_train, embedding)
        if self.dataset_test:
            testset = self._get_graph_mats(self.dataset_test, embedding)
        return trainset, testset, self.tags

    def _get_graph_mats(self, dataset, embedding):

        tfrecord_files = []
        import os

        directory = self.config.name_cache

        if not os.path.exists(directory):
            os.makedirs(directory)

        for i, data in enumerate(dataset):
            name = data.pop('name')
            if self.config.mode_debug:
                print('+++++++++++++++++++++++++++++++++++++++++++++', name)

            tfrecord_file = directory + name + ".tfrecord"
            tfrecord_files.append(tfrecord_file)

            label_tag = []
            embedding_vec = []
            seq_l = []
            visual_vec = []

            if os.path.exists(tfrecord_file):
                print("cached! continue next file")
                continue

            g = Graph(data, None)

            for n in g.nodes:

                if n in g.text_lines:
                    tag = data[n.name]['tag']
                    if self.config.mode_debug:
                        # print row and column to debug
                        cell = n.parent
                        print(n.get_text(), tag, cell)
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
                    tag = 'tablecell'
                elif n in g.cols:
                    tag = 'None'
                elif n in g.rows:
                    tag = 'None'

                emb_v, length, _ = get_vertex_word2vec(n, embedding)
                vis_vec = get_vertex_visual(data[n.name]['font'],data[n.name]['color'], n.get_bbox(),
                                            self.config.max_visual_size)
                visual_vec.append(vis_vec)
                embedding_vec.append(emb_v)
                seq_l.append(length)

                try:
                    index_tag = self.tags.index(tag)
                except:
                    print("EXCEPTION: tag = ", tag)
                    index_tag = 0

                label_tag.append(index_tag)

            label_tag = np.array(label_tag, dtype=np.float)
            visual_vec = np.array(visual_vec)
            embedding_vec = np.array(embedding_vec)
            seq_l = np.array(seq_l)
            save_to_tfrecord(embedding_vec,
                             visual_vec,
                             seq_l,
                             g.adj,
                             label_tag,
                             tfrecord_file)

        return tfrecord_files


class InputDataAccessor(object):
    def __init__(self, class_path, config=EnConfig()):
        self.io_object = None
        self.tags = None
        self.load(class_path)
        self.config = config

    def load(self, class_path):
        """ Function to load dataset using io object and dataset information

        :param class_path:
        :return: loaded dataset in binary form
        """
        with open(class_path) as f:
            data = json.load(f)
            self.tags = data['tags']

    def preprocess(self, embedding, json_input):
        """ Function to preprocess dataset/input into a standard that algorithm can process

        :param json_input:
        :param embedding:
        :return: pre-processed embedding ready to pass into algorithm
        """

        if json_input:
            graph_data = self._get_graph_mats(json_input, embedding)
        else:
            return None

        return graph_data

    def _get_graph_mats(self, json_input, embedding):

        if not isinstance(json_input, dict):
            with open(json_input) as f:
                data = json.load(f)
        else:
            data = json_input

        embedding_vec = []
        seq_l = []
        sum_tok_is_unknown_list = []
        visual_vec = []
        g = Graph(data, None)

        for n in g.nodes:
            if n in g.text_lines:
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

            emb_v, length, tok_is_unknown_list = get_vertex_word2vec(n, embedding)
            vis_vec = get_vertex_visual(data[n.name]['font'], data[n.name]['color'], n.get_bbox(),
                                        self.config.max_visual_size)
            visual_vec.append(vis_vec)
            seq_l.append(length)
            embedding_vec.append(emb_v)
            sum_tok_is_unknown_list+=tok_is_unknown_list

        embedding_vec = np.array(embedding_vec)
        visual_vec = np.array(visual_vec)
        seq_l = np.array(seq_l)

        return embedding_vec, visual_vec, seq_l, np.array(g.adj), g, sum(sum_tok_is_unknown_list)


def get_vertex_word2vec(vertex, embedding):
    try:
        text = unicodedata.normalize("NFD", vertex.get_text())
    except:
        text = "FUCK"
    vec, length, (_, _, tok_is_unknown_list) = embedding.encode(text)
    return vec, length, tok_is_unknown_list


def hex_to_rgb(hex):
    hex = hex.lstrip('#')
    hlen = len(hex)
    return [float(hex[i:i + hlen // 3], 16)/255.0 for i in range(0, hlen, hlen // 3)]


def get_vertex_visual(font, color, box, max_visual_size, max_size=30):
    # Bold,Italic, Normal
    v_c = hex_to_rgb(color)
    v_f = [0.0]*3
    is_normal = True
    i = 0
    for f in ['Bold', 'Italic']:
        if f in font:
            v_f[i] = 1.0
            is_normal = False
        i+=1
    if is_normal:
        v_f[-1] = 1.0

    _,_, w,h = box
    v_s = [min(float(h)/max_size, 1.0)]
    v = v_c+v_f+v_s
    v = v[:max_visual_size] + [0.0] * max(max_visual_size - len(v), 0)
    return v