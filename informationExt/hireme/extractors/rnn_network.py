import tensorflow as tf


class BiLSTM(object):
    def __init__(self, units, dropout, num_layers, name='bi-lstm'):
        self.units = units
        self.dropout = dropout
        self.num_layers = num_layers
        self.name = name

    def __call__(self, inputs, sequence_lengths=None, initial_state_fw=None, initial_state_bw=None, is_training=True):
        outputs = inputs
        states = None
        for layer in range(self.num_layers):
            with tf.variable_scope('{}_{}'.format(self.name, layer), reuse=tf.AUTO_REUSE):
                # By giving a different variable scope to each layer, I've ensured that
                # the weights are not shared among the layers. If you want to share the
                # weights, you can do that by giving variable_scope as "encoder" but do
                # make sure first that reuse is set to tf.AUTO_REUSE

                keep_prob = tf.cond(tf.equal(is_training, tf.constant(True)), lambda: tf.constant(1.0 - self.dropout),
                        lambda: tf.constant(1.0))

                cell_fw = tf.nn.rnn_cell.LSTMCell(self.units, state_is_tuple=False)
                cell_fw = tf.nn.rnn_cell.DropoutWrapper(cell_fw, input_keep_prob=keep_prob,
                                                        output_keep_prob=keep_prob,
                                                        state_keep_prob=keep_prob)

                cell_bw = tf.nn.rnn_cell.LSTMCell(self.units, state_is_tuple=False)
                cell_bw = tf.nn.rnn_cell.DropoutWrapper(cell_bw, input_keep_prob=keep_prob,
                                                        output_keep_prob=keep_prob,
                                                        state_keep_prob=keep_prob)

                outputs, (fw_states, bw_states) = tf.nn.bidirectional_dynamic_rnn(cell_fw,
                                                                                  cell_bw,
                                                                                  inputs=outputs,
                                                                                  sequence_length=sequence_lengths,
                                                                                  initial_state_fw=initial_state_fw,
                                                                                  initial_state_bw=initial_state_bw,
                                                                                  dtype=tf.float32)

                # Concat the forward and backward outputs
                outputs = tf.concat(outputs, -1)
                # Concat the forward and backward states
                states = tf.concat([fw_states, bw_states], -1)

        return outputs, states


class BiGRU(object):
    def __init__(self, units, dropout, num_layers, name='bi-gru'):
        self.units = units
        self.dropout = dropout
        self.num_layers = num_layers
        self.name = name

    def __call__(self, inputs, sequence_lengths=None, initial_state_fw=None, initial_state_bw=None, is_training=None):
        outputs = inputs
        states = None
        for layer in range(self.num_layers):
            with tf.variable_scope('{}_{}'.format(self.name, layer), reuse=tf.AUTO_REUSE):
                # By giving a different variable scope to each layer, I've ensured that
                # the weights are not shared among the layers. If you want to share the
                # weights, you can do that by giving variable_scope as "encoder" but do
                # make sure first that reuse is set to tf.AUTO_REUSE

                keep_prob = tf.cond(tf.equal(is_training, tf.constant(True)), lambda: tf.constant(1.0 - self.dropout),
                                    lambda: tf.constant(1.0))
                cell_fw = tf.nn.rnn_cell.GRUCell(self.units)
                cell_fw = tf.nn.rnn_cell.DropoutWrapper(cell_fw, input_keep_prob=keep_prob,
                                                        output_keep_prob=keep_prob,
                                                        state_keep_prob=keep_prob)

                cell_bw = tf.nn.rnn_cell.GRUCell(self.units)
                cell_bw = tf.nn.rnn_cell.DropoutWrapper(cell_bw, input_keep_prob=keep_prob,
                                                        output_keep_prob=keep_prob,
                                                        state_keep_prob=keep_prob)

                outputs, (fw_states, bw_states) = tf.nn.bidirectional_dynamic_rnn(cell_fw,
                                                                                  cell_bw,
                                                                                  inputs=outputs,
                                                                                  sequence_length=sequence_lengths,
                                                                                  initial_state_fw=initial_state_fw,
                                                                                  initial_state_bw=initial_state_bw,
                                                                                  dtype=tf.float32)

                # Concat the forward and backward outputs
                outputs = tf.concat(outputs, -1)
                # Concat the forward and backward states
                states = tf.concat([fw_states, bw_states], -1)

        return outputs, states
