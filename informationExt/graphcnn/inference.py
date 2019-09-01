# -*- coding: utf-8 -*-
import tensorflow as tf
from graphcnn.model.graph_cnn import get_key_value_model
from graphcnn.data_accessor import InputDataAccessor
import os
import numpy as np
import argparse
import re
from graphcnn.embedding import OurWord2Vec
from pyvi import ViTokenizer
import gensim

from graphcnn.config import PassportConfig
import dateutil.parser as dparser

tf.logging.set_verbosity(tf.logging.DEBUG)
parser = argparse.ArgumentParser()


# get arguments
def get_config():
    config, unparsed = parser.parse_known_args()
    return config


data_arg = parser.add_argument_group('Data')
data_arg.add_argument('--json_path', type=str, default=None, help="json label dataset directory")
config = get_config()


def _value_auto_corect(values):
    index = np.argmax(values['graphcnn_confidence'])
    result = {
        'name': values['name'],
        'graphcnn_confidence': values['graphcnn_confidence'][index],
        'value': values['value'][index]
    }
    return [result]


def _dob_auto_correct(values):
    index = np.argmax(values['graphcnn_confidence'])
    result = {
        'name': values['name'],
        'graphcnn_confidence': values['graphcnn_confidence'][index],
        'value': values['value'][index]
    }
    try:
        dparser.parse(result['value'], fuzzy=True)
        return [result]
    except:
        return None


def _email_phone_auto_correct(values):
    email = _email_auto_correct(values)
    tel = _tel_auto_correct(values)
    result = [i for i in [email, tel] if i]
    if result:
        return result
    else:
        return None


def _email_auto_correct(values):
    index = np.argmax(values['graphcnn_confidence'])
    result = {
        'name': "value_email",
        'graphcnn_confidence': values['graphcnn_confidence'][index],
        'value': values['value'][index]
    }
    pattern = "([a-zA-Z0-9_\-\.]+)@((\[[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.)|(([a-zA-Z0-9\-]+\.)+))([a-zA-Z]{2,4}|[0-9]{1,3})(\]?)$"
    email = re.search(pattern, result['value'])
    if email:
        result['value'] = email.group(0)
        return result
    else:
        return None


def _tel_auto_correct(values):
    for index in range(len(values['value'])):
        result = {
            'name': "value_tel",
            'graphcnn_confidence': values['graphcnn_confidence'][index],
            'value': values['value'][index]
        }

        result['value'] = re.sub("\.|-", "", result['value'])
        phone_regex = re.compile(r"([\(]*\+[084|84|65|03]+[\)]*)?\s*?(\d{2,3})\s*?(\d{3,4})\s*?(\d{3,4})")
        tels = phone_regex.findall(result['value'])
        if len(tels) > 0:
            result['value'] = " ".join(tels[-1])
            return result

    return None


def _skill_auto_corect(values, threshold=0.5):
    arr = np.array(values['graphcnn_confidence'])
    arr = np.argwhere(arr > threshold)

    result = {
        'name': values['name'],
        'graphcnn_confidence': [values['graphcnn_confidence'][i] for i in range(len(values['graphcnn_confidence'])) if
                                i in arr],
        'value': [values['value'][i] for i in range(len(values['value'])) if i in arr]
    }

    return [result]


def _name_auto_correct(values):
    index = np.argmax(values['graphcnn_confidence'])
    result = {
        'name': values['name'],
        'graphcnn_confidence': values['graphcnn_confidence'][index],
        'value': values['value'][index]
    }
    result['value'] = result['value'].split(":")[-1].strip()

    return [result]


def _address_auto_correct(values):
    index = np.argmax(values['graphcnn_confidence'])
    result = {
        'name': values['name'],
        'graphcnn_confidence': values['graphcnn_confidence'][index],
        'value': values['value'][index]
    }
    result['value'] = re.sub("\uf041", "", result['value'].split(":")[-1].strip())

    return [result]


class GraphCnnModel(object):
    def __init__(self, default_en_embedding_path=None, \
                 default_vn_embedding_path=None, \
                 default_unknown_address=None, \
                 default_unknown_exp=None, \
                 default_unknown_skill=None, \
                 is_training=False,
                 default_model_path=None,
                 default_class_path=None,
                 config=PassportConfig()):

        self.output_key = None
        self.output_value = None
        self.sess = None
        self.v = None
        self.adj = None
        self.input_text = None
        self.config = config
        self.model_path = default_model_path

        self.current_file_path = os.path.realpath(__file__)
        self.current_dir = os.path.dirname(self.current_file_path)
        if self.model_path is None:
            self.model_path = os.path.join(self.current_dir, config.default_model_path)
        if default_class_path is None:
            default_class_path = os.path.join(self.current_dir, config.default_class_path)
        if default_en_embedding_path is None:
            default_en_embedding_path = os.path.join(self.current_dir, config.default_en_embedding_path)
        if default_vn_embedding_path is None:
            default_vn_embedding_path = os.path.join(self.current_dir, config.default_vn_embedding_path)
        if default_unknown_address is None:
            default_unknown_address = os.path.join(self.current_dir, config.default_unknown_address)
        if default_unknown_exp is None:
            default_unknown_exp = os.path.join(self.current_dir, config.default_unknown_exp)
        if default_unknown_skill is None:
            default_unknown_skill = os.path.join(self.current_dir, config.default_unknown_skill)

        # tf.reset_default_graph()
        self.g = tf.Graph()

        self.is_training = is_training
        self.global_step = None
        self.input_data_accessor = InputDataAccessor(default_class_path)

        self.tags = self.input_data_accessor.tags

        wv_paths = [default_en_embedding_path,
                    default_vn_embedding_path]
        oov = [default_unknown_address, \
               default_unknown_exp, \
               default_unknown_skill]
        tokenizers = [gensim.utils, ViTokenizer]

        self.embedding = OurWord2Vec(wv_paths,
                                     config.max_seq_l,
                                     method='merged',
                                     oov=oov,
                                     tokenizers=tokenizers)

        # self.embedding = None

        self.load_model()
        self.auto_function_dict = {
            'value_name': _name_auto_correct,
            'value_skill': _skill_auto_corect,
            'value_dob': _dob_auto_correct,
            'value_email': _email_phone_auto_correct,
            'value_tel': _email_phone_auto_correct,
            'value_address': _address_auto_correct
        }

    def load_model(self, config=PassportConfig()):
        """
        Load model
        :return: None
        """

        with self.g.as_default():
            self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True), graph=self.g)
            with self.sess.as_default():
                self.adj = tf.placeholder(dtype=tf.float32, shape=[1, None, self.config.egde, None], name='input_adj')

                self.input_text = tf.placeholder(dtype=tf.float32, shape=[None, config.max_seq_l, config.max_features],
                                                 name='input_emb_vertices')

                self.seq_l = tf.placeholder(dtype=tf.int32, shape=[None], name='seq_l')

                self.global_step = tf.Variable(0, name='global_step', trainable=False, dtype=tf.int64)

                self.output_tag = get_key_value_model(self.adj,
                                                      self.input_text,
                                                      self.seq_l,
                                                      tf.constant(self.is_training, tf.bool),
                                                      len(self.tags),
                                                      self.model_path,
                                                      self.global_step,
                                                      sess=self.sess,
                                                      )

    def predict(self, json_input):
        input_text, seq_l, adj, graph = self.input_data_accessor.preprocess(self.embedding, json_input)
        with self.g.as_default():
            with self.sess.as_default():
                input_text = input_text
                adj = np.expand_dims(adj, 0)
                tag = self.sess.run([self.output_tag],
                                    feed_dict={self.input_text: input_text,
                                               self.seq_l: seq_l,
                                               self.adj: adj})

                return self.post_process(graph, self.tags, tag[0])

    def auto_correct(self, key, values):
        return self.auto_function_dict.get(key, _value_auto_corect)(values)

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
            else:
                correct = self.auto_correct(d['name'], d)
            if correct:
                result += correct
        return result
