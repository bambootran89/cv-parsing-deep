#!venv/bin/python
# -*- coding: utf-8 -*-

"""
Filename: hireme.py
Implementation of graph-cnn model
"""
__author__ = 'bamboo'

from hireme.model.bi_network import BiGRU
from hireme.model.graphcnn import layers
from hireme.config import EnConfig
from hireme import modeling as modeling, optimization as optimization
import tensorflow as tf


def residual_block(input, adj, hidden_state, is_training, global_step, name):
    layer1 = make_graphcnn_layer(input, adj, hidden_state // 2,
                                 is_training, global_step, name=name + "_layer1_block")
    '''
    layer2 = make_graphcnn_layer(layer1, adj, hidden_state // 4,
                                 is_training, global_step, name=name + "_layer2_block")

    layer3 = make_graphcnn_layer(layer2, adj, hidden_state // 2,
                                 is_training, global_step, name=name + "_layer3_block")
    '''
    layer4 = make_graphcnn_layer(layer1, adj, hidden_state,
                                 is_training, global_step, name=name + "_layer4_block")

    layer5 = make_graphcnn_layer(tf.concat([input, layer4], axis=-1), adj, hidden_state,
                                 is_training, global_step, name=name + "_concat_block")

    layer5 = make_dropout_layer(layer5, is_training, keep_prob=0.75, name=name + "_block_dropout")

    return layer5


def get_key_value_model(adj, input_text, vis_v, seq_l, is_training, num_tag, init_checkpoint,
                        global_step, sess=None, config=EnConfig()):
    biGRU_model = BiGRU(units=128, dropout=0.35, num_layers=1, name='bi-gru_encoder_tag')

    v_embedding, v_states = biGRU_model(input_text, seq_l, initial_state_fw=None, initial_state_bw=None,
                                        is_training=is_training)

    layer1 = tf.expand_dims(tf.concat([v_states, vis_v], axis=-1), axis=0)

    adj = make_dropout_layer(adj, is_training, keep_prob=0.75, name="adj_dropout")

    r_block_0 = residual_block(layer1, adj, config.graphcnn_tag_layer, is_training, global_step,
                               name="block_tag_0")
    adj = make_dropout_layer(adj, is_training, keep_prob=0.75, name="adj_dropout")

    r_block_1 = residual_block(r_block_0, adj, config.graphcnn_tag_layer, is_training, global_step,
                               name="block_tag_1")

    output_tag = make_embedding_layer(r_block_1,
                                      num_tag,
                                      is_training,
                                      global_step,
                                      name='final_tag',
                                      with_bn=False,
                                      with_act_func=False)

    if sess is not None:
        saver = tf.train.Saver()
        sess.run(tf.global_variables_initializer())
        ckpt = tf.train.get_checkpoint_state(checkpoint_dir=init_checkpoint)
        saver.restore(sess, ckpt.model_checkpoint_path)

    else:
        tvars = tf.trainable_variables()
        initialized_variable_names = {}
        try:
            if init_checkpoint:
                (assignment_map, initialized_variable_names
                 ) = modeling.get_assignment_map_from_checkpoint(tvars, init_checkpoint)

                tf.train.init_from_checkpoint(init_checkpoint, assignment_map)
        except:
            print("couldn't init from checkpoint!, start over")

        print("**** Trainable Variables ****")
        for var in tvars:
            init_string = ""
            if var.name in initialized_variable_names:
                init_string = ", *INIT_FROM_CKPT*"
            print("  name = %s, shape = %s%s" % (var.name, var.shape,
                                                 init_string))

    return output_tag


def model_fn_builder(num_tag, init_checkpoint, learning_rate,
                     num_train_steps, num_warmup_steps, config=EnConfig()):
    """Returns `model_fn` closure for TPUEstimator."""

    def model_fn(features, labels, mode, params):
        """The `model_fn` for TPUEstimator."""

        tf.logging.info("*** Features ***")
        for name in sorted(features.keys()):
            tf.logging.info("  name = %s, shape = %s" % (name, features[name].shape))

        input_text = tf.reshape(features['input_text'], (-1, config.max_seq_l, config.max_features))
        seq_l = tf.reshape(features['seq_l'], (-1,))
        vis_v = tf.reshape(features['vis_v'], (-1, config.max_visual_size))

        adj = features['adj']
        lb_tag = features['lb_tag']

        shape = features['shape'][0]
        adj = tf.reshape(adj, [1, tf.cast(shape[-1], tf.int32), config.egde, tf.cast(shape[-1], tf.int32)])

        is_training = tf.constant(mode == tf.estimator.ModeKeys.TRAIN, tf.bool)
        global_step = tf.Variable(0, name='global_step', trainable=False)

        output_tag = get_key_value_model(adj, input_text, vis_v, seq_l,
                                         is_training, num_tag,
                                         init_checkpoint, global_step,config=config)

        lb_tag = tf.cast(lb_tag, tf.int64)

        tag_cross_entropy = tf.losses.sparse_softmax_cross_entropy(logits=output_tag,
                                                                   labels=lb_tag)

        losses = {"tag":  tf.reduce_mean(tag_cross_entropy),
                  }

        loss = 0

        cof = {"tag": 1.0}

        for key in losses:
            loss += losses[key] * cof[key]

        if type(loss) == tuple:
            loss = loss[0]

        if mode == tf.estimator.ModeKeys.TRAIN:
            tvars = tf.trainable_variables()
            train_op = optimization.create_optimizer(
                loss, learning_rate, num_train_steps, num_warmup_steps, tvars, offset=params['global_step_offset'])

            output_spec = tf.estimator.EstimatorSpec(mode=mode,
                                                     loss=loss,
                                                     train_op=train_op)

        elif mode == tf.estimator.ModeKeys.EVAL:

            def metric_fn(out_tag, labels_tag):

                """Computes the loss and accuracy of the model."""
                # Tag
                tag_predictions = tf.argmax(out_tag, axis=-1, output_type=tf.int32)

                masked_tag_predictions = tf.reshape(tag_predictions, [-1])

                masked_tag_label = tf.reshape(labels_tag, [-1])

                masked_tag_accuracy = tf.metrics.accuracy(
                    labels=masked_tag_label,
                    predictions=masked_tag_predictions
                )

                masked_tag_precision = {"tag_precision_at_%d" % i: tf.metrics.precision_at_k(

                    labels=tf.expand_dims(labels_tag, axis=-1),

                    predictions=out_tag,

                    k=1,

                    # weights=m_key,

                    class_id=i,

                ) for i in range(num_tag)}

                masked_tag_recall = {"tag_recall_at_%d" % i: tf.metrics.recall_at_k(

                    labels=tf.expand_dims(labels_tag, axis=-1),

                    predictions=out_tag,

                    k=1,

                    # weights=m_key,

                    class_id=i,

                ) for i in range(num_tag)}

                acc = {
                    "masked_tag_accuracy": masked_tag_accuracy,
                }

                return {**acc, **masked_tag_precision, **masked_tag_recall}

            eval_metrics = metric_fn(output_tag, lb_tag)

            output_spec = tf.estimator.EstimatorSpec(

                mode=mode,

                loss=loss,

                eval_metric_ops=eval_metrics,

            )
        elif mode == tf.estimator.ModeKeys.PREDICT:
            predictions = {'tag': output_tag}
            output_spec = tf.estimator.EstimatorSpec(
                mode=mode,
                predictions=predictions,
            )
        else:
            raise ValueError("Only TRAIN and EVAL modes are supported: %s" % (mode))

        return output_spec

    return model_fn


def input_fn_builder(input_files,
                     is_training,
                     num_cpu_threads=4):
    """Creates an `input_fn` closure to be passed to TPUEstimator."""

    def input_fn(params):
        """The actual input function."""
        batch_size = params["batch_size"]

        keys_to_features = {
            'emb_v': tf.VarLenFeature(tf.float32),
            'emb_v_s': tf.VarLenFeature(tf.int64),
            'vis_v': tf.VarLenFeature(tf.float32),
            'vis_v_s': tf.VarLenFeature(tf.int64),
            'seq_l': tf.VarLenFeature(tf.float32),
            'seq_l_s': tf.VarLenFeature(tf.int64),
            'adj': tf.VarLenFeature(tf.float32),
            'adj_s': tf.VarLenFeature(tf.int64),
            'lb_tag': tf.VarLenFeature(tf.float32),
            'lb_tag_s': tf.VarLenFeature(tf.int64),
        }

        # For training, we want a lot of parallel reading and shuffling.
        # For eval, we want no shuffling and parallel reading doesn't matter.
        if is_training:
            d = tf.data.Dataset.from_tensor_slices(tf.constant(input_files))
            d = d.repeat(params['iterations_per_loop'])
            d = d.shuffle(buffer_size=len(input_files))

            # `cycle_length` is the number of parallel files that get read.
            cycle_length = min(num_cpu_threads, len(input_files))

            # `sloppy` mode means that the interleaving is not exact. This adds
            # even more randomness to the training pipeline.
            d = d.apply(
                tf.contrib.data.parallel_interleave(
                    tf.data.TFRecordDataset,
                    sloppy=is_training,
                    cycle_length=cycle_length))
            d = d.shuffle(buffer_size=100)
        else:
            d = tf.data.TFRecordDataset(input_files)
            # Since we evaluate for a fixed number of steps we don't want to encounter
            # out-of-range exceptions.
            d = d.repeat(1)

        # We must `drop_remainder` on training because the TPU requires fixed
        # size dimensions. For eval, we assume we are evaluating on the CPU or GPU
        # and we *don't* want to drop the remainder, otherwise we wont cover
        # every sample.
        d = d.apply(
            tf.contrib.data.map_and_batch(
                lambda record: _decode_record(record, keys_to_features),
                batch_size=batch_size,
                num_parallel_batches=num_cpu_threads,
                drop_remainder=True)).prefetch(batch_size)
        return d

    return input_fn


def _decode_record(data, keys_to_features):
    data_parsed = tf.parse_single_example(data, keys_to_features)

    emb_v = tf.sparse_tensor_to_dense(tf.cast(data_parsed['emb_v'], tf.float32))
    emb_v_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['emb_v_s'], tf.int64))

    vis_v = tf.sparse_tensor_to_dense(tf.cast(data_parsed['vis_v'], tf.float32))
    vis_v_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['vis_v_s'], tf.int64))

    seq_l = tf.sparse_tensor_to_dense(tf.cast(data_parsed['seq_l'], tf.float32))
    seq_l_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['seq_l_s'], tf.int64))

    adj = tf.sparse_tensor_to_dense(tf.cast(data_parsed['adj'], tf.float32))
    adj_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['adj_s'], tf.int64))

    label_tag = tf.sparse_tensor_to_dense(tf.cast(data_parsed['lb_tag'], tf.float32))
    label_tag_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['lb_tag_s'], tf.int64))

    features = {'input_text': tf.cast(tf.reshape(emb_v, emb_v_shape), tf.float32),
                'vis_v': tf.cast(tf.reshape(vis_v, vis_v_shape), tf.float32),
                'seq_l': tf.cast(tf.reshape(seq_l, seq_l_shape), tf.int32),
                'adj': tf.cast(tf.reshape(adj, adj_shape), tf.float32),
                'lb_tag': tf.cast(tf.reshape(label_tag, label_tag_shape), tf.int32), 'shape': adj_shape}
    return features


def make_batchnorm_layer(v_layer, is_training, global_step):
    v_layer = layers.make_bn(
        v_layer, is_training, num_updates=global_step)
    return v_layer


# Equivalent to 0-hop filter
def make_embedding_layer(v_layer, no_filters, is_training, global_step, name=None, with_bn=True, with_act_func=True):
    with tf.variable_scope(name, default_name='Embed') as scope:
        v_layer = layers.make_embedding_layer(
            v_layer, no_filters)
        if with_bn:
            v_layer = make_batchnorm_layer(v_layer, is_training, global_step)
        if with_act_func:
            v_layer = tf.nn.relu(v_layer)
    return v_layer


def make_dropout_layer(v_layer, is_training, keep_prob=0.5, name=None):
    with tf.variable_scope(name, default_name='Dropout') as scope:
        v_layer = tf.cond(is_training, lambda: tf.nn.dropout(
            v_layer, keep_prob=keep_prob), lambda: v_layer)
    return v_layer


def make_graphcnn_layer(v_layer, adj, no_filters, is_training, global_step, name=None, with_bn=True,
                        with_act_func=True):
    with tf.variable_scope(name, default_name='Graph-CNN') as scope:
        v_layer = layers.make_graphcnn_layer(v_layer, adj, no_filters)
        if with_bn:
            v_layer = make_batchnorm_layer(v_layer, is_training, global_step)
        if with_act_func:
            v_layer = tf.nn.relu(v_layer)

    return v_layer