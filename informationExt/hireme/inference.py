# -*- coding: utf-8 -*-
__author__ = 'bamboo'
import tensorflow as tf
from hireme.model.graph_cnn import get_key_value_model
from hireme.data_accessor import InputDataAccessor
import os
import numpy as np
import argparse
from hireme.embedding import OurWord2Vec

from hireme.config import EnConfig

tf.logging.set_verbosity(tf.logging.DEBUG)
parser = argparse.ArgumentParser()
from embeddings import GloveEmbedding, KazumaCharEmbedding


class Singleton(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


class BaseHiremeModel(object):
    def __init__(self, default_en_embedding_path=None, \
                 default_vn_embedding_path=None, \
                 is_training=False,
                 default_model_path=None,
                 default_class_path=None,
                 config=EnConfig()):

        self.output_key = None
        self.output_value = None
        self.sess = None
        self.v = None
        self.adj = None
        self.input_text = None
        self.vis_v = None
        self.config = config
        self.model_path = default_model_path

        self.current_file_path = os.path.realpath(__file__)
        self.current_dir = os.path.dirname(self.current_file_path)
        if self.model_path is None:
            self.model_path = os.path.join(self.current_dir, self.config.default_model_path)
        if default_class_path is None:
            default_class_path = os.path.join(self.current_dir, self.config.default_class_path)
        if default_en_embedding_path is None:
            default_en_embedding_path = os.path.join(self.current_dir, self.config.default_en_embedding_path)
        if default_vn_embedding_path is None:
            default_vn_embedding_path = os.path.join(self.current_dir, self.config.default_vn_embedding_path)

        # tf.reset_default_graph()
        self.g = tf.Graph()

        self.is_training = is_training
        self.global_step = None
        self.input_data_accessor = InputDataAccessor(default_class_path, config=self.config)

        self.tags = self.input_data_accessor.tags

        oov = None
        tokenizers = [None, None]
        if isinstance(self.config, EnConfig):
            print("english embedding")
            #embedding_path = default_en_embedding_path
            embedding_path = (GloveEmbedding(), 300)
        else:
            print("vietnamese embedding")
            embedding_path = default_vn_embedding_path
        self.embedding = OurWord2Vec([embedding_path, (KazumaCharEmbedding(), 100)],
                                     self.config.max_seq_l,
                                     method='concat',
                                     oov=oov,
                                     tokenizers=tokenizers)

        self.load_model()

    def load_model(self):
        """
        Load model
        :return: None
        """

        with self.g.as_default():
            self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True), graph=self.g)
            with self.sess.as_default():
                self.adj = tf.placeholder(dtype=tf.float32, shape=[1, None, self.config.egde, None], name='input_adj')

                self.input_text = tf.placeholder(dtype=tf.float32,
                                                 shape=[None, self.config.max_seq_l, self.config.max_features],
                                                 name='input_emb_vertices')
                self.vis_v = tf.placeholder(dtype=tf.float32,
                                                 shape=[None, self.config.max_visual_size],
                                                 name='visual_vertices')

                self.seq_l = tf.placeholder(dtype=tf.int32, shape=[None], name='seq_l')

                self.global_step = tf.Variable(0, name='global_step', trainable=False, dtype=tf.int64)

                self.output_tag = get_key_value_model(self.adj,
                                                      self.input_text,
                                                      self.vis_v,
                                                      self.seq_l,
                                                      tf.constant(self.is_training, tf.bool),
                                                      len(self.tags),
                                                      self.model_path,
                                                      self.global_step,
                                                      sess=self.sess,
                                                      config=self.config
                                                      )

    def feed_data(self, json_input):
        input_text, vis_v, seq_l, adj, graph, num_unknown_words = self.input_data_accessor.preprocess(self.embedding,
                                                                                               json_input)
        input_data = (input_text, vis_v, seq_l, adj, graph)

        return input_data, num_unknown_words

    def predict(self, input_data):
        input_text, vis_v, seq_l, adj, graph = input_data
        with self.g.as_default():
            with self.sess.as_default():
                input_text = input_text
                adj = np.expand_dims(adj, 0)
                tag = self.sess.run([self.output_tag],
                                    feed_dict={self.input_text: input_text,
                                               self.vis_v: vis_v,
                                               self.seq_l: seq_l,
                                               self.adj: adj})
                try:
                    return self.post_process(graph, self.tags, tag[0])
                except:
                    return []

    def post_process(self, graph, name_class, pred):
        assigned_keys = []
        data = []

        confidences = []
        pred = np.squeeze(pred)
        for prob in pred:
            ps = np.exp(prob)
            ps = ps / np.sum(ps)
            confidences.append(np.max(ps))
        print(pred.shape)
        pred = np.argmax(pred, axis=1)
        print(pred.shape)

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

        result = []

        for d in data:
            if "tag" in d['name']:
                correct = [d]
                result += correct
        return result


class EnHiremeModel(BaseHiremeModel, metaclass=Singleton):
    def __init__(self, *args, **kwargs):
        BaseHiremeModel.__init__(self, *args, **kwargs)


class VnHiremeModel(BaseHiremeModel, metaclass=Singleton):
    def __init__(self, *args, **kwargs):
        BaseHiremeModel.__init__(self, *args, **kwargs)


