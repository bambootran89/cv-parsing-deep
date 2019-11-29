from hireme.en_extractors.rnn_network import BiLSTM, BiGRU
import tensorflow as tf


class Tagger(object):
    def __init__(self, params):
        self.dropout = params['dropout']
        self.num_layers = params['layer_num']
        self.hidden_size = params['hidden_size']

        self.embedding_model = BiGRU(units=self.hidden_size, dropout=self.dropout,
                                     num_layers=self.num_layers, name='bi-gru')

        self.tagger_model = BiLSTM(units=self.hidden_size, dropout=self.dropout,
                                   num_layers=self.num_layers, name='bi-lstm')

    def __call__(self, inputs,
                 sequence_lengths=None,
                 addition_embedding=None,
                 initial_state_fw_embedding=None,
                 initial_state_bw_embedding=None,
                 initial_state_fw_tagger=None,
                 initial_state_bw_tagger=None,
                 is_training=None):
        """

        :param inputs:
        :param sequence_lengths:
        :param addition_embedding:
        :param initial_state_fw_embedding:
        :param initial_state_bw_embedding:
        :param initial_state_fw_tagger:
        :param initial_state_bw_tagger:
        :param is_training:
        :return:
        """
        embedding_outputs, _ = self.embedding_model(inputs,
                                                    sequence_lengths,
                                                    initial_state_fw_embedding,
                                                    initial_state_bw_embedding,
                                                    is_training)

        if addition_embedding is not None:
            embedding_outputs_shape = embedding_outputs.get_shape()
            addition_embedding = tf.tile(tf.expand_dims(addition_embedding, axis=1),
                                         (1, embedding_outputs_shape[1], 1))
            embedding_outputs = tf.concat([addition_embedding, embedding_outputs],
                                          axis=-1)

        tagger_outputs, tagger_states = self.tagger_model(embedding_outputs,
                                                          sequence_lengths,
                                                          initial_state_fw_tagger,
                                                          initial_state_bw_tagger,
                                                          is_training)

        return tagger_outputs, tagger_states


def tagger_model_fn(inputs, labels, num_tagger, sequence_lengths_utt):
    """
    :param inputs:
    :param labels:
    :param num_tagger:
    :param sequence_lengths_utt:
    :return:
    """
    logits = tf.keras.layers.TimeDistributed(tf.layers.Dense(num_tagger))(inputs)

    # Linear-CRF.
    log_likelihood, transition_params = tf.contrib.crf.crf_log_likelihood(logits, labels, sequence_lengths_utt)
    loss = tf.reduce_mean(-log_likelihood)

    return logits, transition_params, loss


def create_tagger_model(params, addition_embedding=None):
    inputs = tf.placeholder(dtype=tf.float32, shape=[None, params['sequence_lengths'], params['emb_dim']],
                            name='inputs')
    sequence_lengths = tf.placeholder(dtype=tf.int32, shape=[None], name='sequence_lengths')

    labels = tf.placeholder(dtype=tf.int32,
                            shape=[None, params['sequence_lengths']],
                            name='labels')
    is_training = tf.placeholder(dtype=tf.bool,
                                 name='is_training')
    tagger_model = Tagger(params)

    outputs, states = tagger_model(inputs,
                                   addition_embedding=addition_embedding,
                                   sequence_lengths=sequence_lengths,
                                   is_training=is_training)

    logits, transition_params, loss = tagger_model_fn(outputs, labels, params['num_tagger'], sequence_lengths)

    return inputs, sequence_lengths, labels, is_training, logits, transition_params, loss