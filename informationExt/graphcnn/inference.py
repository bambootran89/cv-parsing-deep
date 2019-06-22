# -*- coding: utf-8 -*-
import tensorflow as tf
from graphcnn.model.graph_cnn import get_key_value_model
from graphcnn.data_accessor import InputDataAccessor
import os
import numpy as np
import argparse
import re
from graphcnn.embedding import Word2VecModel
from graphcnn.embedding import Tfidfmodel
from sklearn.externals import joblib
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
        'name':values['name'],
        'graphcnn_confidence': values['graphcnn_confidence'][index],
        'value':values['value'][index]
    }
    return [result]

def _dob_auto_correct(values):

    index = np.argmax(values['graphcnn_confidence'])
    result = {
        'name':values['name'],
        'graphcnn_confidence': values['graphcnn_confidence'][index],
        'value':values['value'][index]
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

        result['value'] = re.sub("\.|-","", result['value'])
        phone_regex = re.compile(r"([\(]*\+[084|84|65|03]+[\)]*)?\s*?(\d{2,3})\s*?(\d{3,4})\s*?(\d{3,4})")
        tels = phone_regex.findall(result['value'])
        if len(tels)>0:
            result['value'] = " ".join(tels[-1])
            return result

    return None

def _skill_auto_corect(values, threshold=0.93):

    arr = np.array(values['graphcnn_confidence'])
    arr = np.argwhere(arr > threshold)

    result = {
        'name': values['name'],
        'graphcnn_confidence': [values['graphcnn_confidence'][i] for i in range(len(values['graphcnn_confidence'])) if i in arr],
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
    result['value'] = re.sub("\uf041","",result['value'].split(":")[-1].strip())

    return [result]


class GraphCnnModel(object):
    def __init__(self, class_path=None, model_path=None, embedding_path = None, num_feature_path=None, vocab_path=None,
                 is_training=False, config=PassportConfig()):

        default_model_path = config.default_model_path
        default_class_path = config.default_class_path
        default_embedding_path = config.default_embedding_path
        default_num_feature_path = config.default_num_feature_path
        default_vocab_path = config.default_vocab_path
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
        if embedding_path is None:
            embedding_path = os.path.join(self.current_dir, default_embedding_path)
        if num_feature_path is None:
            num_feature_path = os.path.join(self.current_dir, default_num_feature_path)

        if vocab_path is None:
            vocab_path = os.path.join(self.current_dir, default_vocab_path)

        self.vocab = np.load(vocab_path,allow_pickle=True).item()
        # tf.reset_default_graph()
        self.g = tf.Graph()

        self.is_training = is_training
        self.global_step = None
        self.input_data_accessor = InputDataAccessor(class_path)
        self.tokenizer = joblib.load(embedding_path)
        self.num_feature = np.load(num_feature_path)

        self.classes_value = self.input_data_accessor.classes_value
        self.classes_key = self.input_data_accessor.classes_key

        self.load_model()
        self.auto_function_dict = {
            'value_name': _name_auto_correct,
            'value_skill': _skill_auto_corect,
            'value_dob': _dob_auto_correct,
            'value_email':_email_phone_auto_correct,
            'value_tel':_email_phone_auto_correct,
            'value_address':_address_auto_correct
        }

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
        input_text, v, adj, graph = self.input_data_accessor.preprocess(self.tokenizer, json_input,self.vocab)
        with self.g.as_default():
            with self.sess.as_default():
                v = np.expand_dims(v,0)
                input_text = np.expand_dims(input_text, 0)
                adj = np.expand_dims(adj,0)

                value, key = self.sess.run([self.output_value, self.output_key],
                                           feed_dict={self.v: v,
                                                      self.input_text: input_text,
                                                      self.adj: adj})

                return self.post_process(graph, self.classes_key,key[0]), \
                       self.post_process(graph, self.classes_value,value[0])

        return None, None

    def auto_correct(self, key, values):
        return self.auto_function_dict.get(key, _value_auto_corect)(values)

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

        result = []

        for d in data:
            correct = self.auto_correct(d['name'], d)
            if correct:
                result+=correct
        return result


if __name__ == '__main__':

    test_sample = "../test/sample.json"
    graph_model = GraphCnnModel()
    import time
    time1 = time.time()
    for i in range(1):
        key, value = graph_model.predict(test_sample)
    time2 = time.time()
    print((time2-time1)/1)
    print("value",value)
    print("key",key)