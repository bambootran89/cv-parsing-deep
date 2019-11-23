# -*- coding: utf-8 -*-
from hireme.embedding import OurWord2Vec
from hireme.extractors.tagger_utils import *
import tensorflow as tf
import re

tf.logging.set_verbosity(tf.logging.DEBUG)
import datetime
import os
import sys
from embeddings import GloveEmbedding, KazumaCharEmbedding


class Singleton(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


class TaggerModel(metaclass=Singleton):
    def __init__(self, params):
        # tf.reset_default_graph()

        self.preprocessor = OurWord2Vec([(GloveEmbedding(), 300), (KazumaCharEmbedding(), 100)],
                                        maxlen=params['sequence_lengths'], params=params,
                                        tokenizers=[None, None], set_stop_words=[])
        self.g = tf.Graph()
        self.load_model(params)

    def load_model(self, params):
        """
        Load model
        :return: None
        """

        with self.g.as_default():
            tfconfig = tf.ConfigProto()
            tfconfig.gpu_options.allocator_type = 'BFC'
            tfconfig.gpu_options.allow_growth = True
            tfconfig.gpu_options.per_process_gpu_memory_fraction = 0.95
            self.sess = tf.Session(config=tfconfig, graph=self.g)
            self.p_inputs, self.p_sequence_lengths, self.p_labels, self.p_is_training, self.logits, self.transition_params, self.loss = \
                create_tagger_model(params,
                                    addition_embedding=None)

            # record loss

            # check variables memory
            variable_count = np.sum(
                np.array([np.prod(np.array(v.get_shape().as_list())) for v in tf.trainable_variables()]))
            print("total variables :", variable_count)

            # record loss
            tf.summary.scalar("loss", self.loss)
            merged = tf.summary.merge_all()

            self.saver = tf.train.Saver()

            with self.sess.as_default():

                os.makedirs(os.path.join(params['model_path'], "Check_Point"),
                            exist_ok=True)  # make folder to save model
                os.makedirs(os.path.join(params['model_path'], "logs"), exist_ok=True)  # make folder to save log
                print("model path :", params['model_path'])
                ckpt = tf.train.get_checkpoint_state(checkpoint_dir="%s" % os.path.join(params['model_path'],
                                                                                        "Check_Point"))
                try:
                    ckpt_list = ckpt.all_model_checkpoint_paths
                except:
                    ckpt_list = []
                loaded = 0
                for model in ckpt_list:
                    print(model)
                    if params['model_num'] == int(
                            model.split("-")[-1]):  # find ckpt file which matches configuration model number
                        print("ckpt file is loaded !", model)
                        loaded = 1
                        self.saver.restore(self.sess, model)  # restore variables from selected ckpt file
                        break
                if loaded == 0:
                    try:
                        self.saver.restore(self.sess, ckpt.model_checkpoint_path)
                    except:
                        print("not found anything to load")
                        '''
                        if is_training:
                            print("train from scratch!")
                        else:
                            print("no model for evaluating")
                            raise Exception
                        '''

    def predict(self, inputs, params, dropout=0.0, loc=None):

        assert loc is not None

        is_training = False
        with self.g.as_default():
            with self.sess.as_default():
                if isinstance(inputs, list):
                    pass
                else:
                    inputs = [inputs]

                post_inputs = inputs

                data_inputs, data_seqs, _, tokens, loc_tokens = make_feed_data(post_inputs, self.preprocessor, dropout,
                                                                               is_training, loc=loc)

                output, trans = self.sess.run([self.logits, self.transition_params],
                                              feed_dict={
                                                  self.p_inputs: data_inputs,
                                                  self.p_sequence_lengths: data_seqs,
                                                  self.p_is_training: is_training,
                                              })
                slot_frame_predict = extract_slot_value_pairs(data_seqs,
                                                              output,
                                                              trans,
                                                              tokens,
                                                              params)

                loc_slot_frame_predict = extract_slot_value_pairs(data_seqs,
                                                                  output,
                                                                  trans,
                                                                  loc_tokens,
                                                                  params)

                return slot_frame_predict, loc_slot_frame_predict

    def evaluate(self, params, inputs, dropout):
        """

        :param params:
        :param inputs:
        :param labels:
        :param preprocessor:
        :param dropout:
        :return:
        """
        is_training = False

        with self.g.as_default():
            with self.sess.as_default():
                data_inputs, data_seqs, data_labels, tokens, _ = make_feed_data(inputs, self.preprocessor,
                                                                                dropout=dropout,
                                                                                is_training=is_training)
                output, trans = self.sess.run([self.logits, self.transition_params],
                                              feed_dict={
                                                  self.p_inputs: data_inputs,
                                                  self.p_sequence_lengths: data_seqs,
                                                  self.p_labels: data_labels,
                                                  self.p_is_training: is_training,
                                              })

                slot_frame_groundtruth = extract_slot_value_pairs(data_seqs,
                                                                  data_labels,
                                                                  None,
                                                                  tokens,
                                                                  params)

                slot_frame_predict = extract_slot_value_pairs(data_seqs,
                                                              output,
                                                              trans,
                                                              tokens,
                                                              params)

                return slot_frame_predict, slot_frame_groundtruth

    def train(self, params, inputs, inputs_test):
        params.update(
            {
                'num_train_steps': len(inputs) * params['epochs'] // params['batchsize'],
                'num_warmup_steps': int(0.15 * len(inputs) * params['epochs'] // params['batchsize'])
            }
        )
        is_training = True

        ner_limit = set(
            [re.sub("B-|I-|O", "", s) for s in params['id_to_iob'].values() if len(re.sub("B-|I-|O", "", s)) > 0])
        with self.g.as_default():
            trainable_vars = tf.trainable_variables()

            # check variables memory
            variable_count = np.sum(
                np.array([np.prod(np.array(v.get_shape().as_list())) for v in tf.trainable_variables()]))
            print("total variables :", variable_count)
            self.train_op = create_train_op(params, self.loss, trainable_vars)
            self.sess.run(tf.global_variables_initializer())
            # writer = tf.summary.FileWriter(os.path.join(params['model_path'], "logs"), self.sess.graph)
            self.sess.graph.finalize()
            with self.sess.as_default():

                step = 0
                the_best_loss = 9999
                dropout = 0.0
                for e in range(0, params['epochs']):
                    if e > 100 and e % 50 == 0 and dropout < 0.5:
                        dropout += 0.025

                    data_inputs, data_seqs, data_labels, data_tokens, _ = make_feed_data(inputs,
                                                                                         self.preprocessor,
                                                                                         dropout,
                                                                                         is_training=is_training)

                    mean_loss = []
                    for i in range(0, len(data_inputs), params['batchsize']):
                        sample_inputs = sample_batch(data_inputs, start=i, params=params)
                        sample_labels = sample_batch(data_labels, start=i, params=params)
                        sample_seqs = sample_batch(data_seqs, start=i, params=params)
                        sample_tokens = sample_batch(data_tokens, start=i, params=params)

                        _, _loss, _logits, _trans = self.sess.run(
                            [self.train_op, self.loss, self.logits, self.transition_params],
                            feed_dict={
                                self.p_inputs: sample_inputs,
                                self.p_sequence_lengths: sample_seqs,
                                self.p_labels: sample_labels,
                                self.p_is_training: is_training,
                            })

                        mean_loss.append(_loss)
                        step += 1
                    print("avg loss of this epoch %d: " % e, np.mean(mean_loss))
                    data_inputs_test, data_seqs_test, data_labels_test, data_tokens_test = make_feed_data(
                        inputs_test,
                        self.preprocessor,
                        0.0,
                        is_training=False)
                    _, _loss_test, _logits_test, _trans = self.sess.run([self.train_op,
                                                                         self.loss, self.logits,
                                                                         self.transition_params],
                                                                        feed_dict={self.p_inputs: data_inputs_test,
                                                                                   self.p_sequence_lengths: data_seqs_test,
                                                                                   self.p_labels: data_labels_test,
                                                                                   self.p_is_training: is_training})

                    p, t = self.evaluate(params, inputs_test, 0.0)
                    print("acc_f1: ", acc_f1(p, t, keys=ner_limit))
                    print("levenshtein_acc_f1: ", levenshtein_acc_f1(p, t, keys=ner_limit))

                    print("avg loss test: ", np.mean(_loss_test))

                    if the_best_loss > np.mean(mean_loss):
                        the_best_loss = np.mean(mean_loss)
                        self.saver.save(self.sess,
                                        os.path.join(params['model_path'], "Check_Point/model_the_best.ckpt"),
                                        global_step=step)
                self.saver.save(self.sess, os.path.join(params['model_path'], "Check_Point/model_the_end.ckpt"),
                                global_step=step)
