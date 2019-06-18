#!venv/bin/python
# -*- coding: utf-8 -*-

"""
Filename: graphcnn.py
Implementation of graph-cnn model
"""
__author__ = 'bamboo'

import tensorflow as tf
from graphcnn.model.graphcnn import layers
from graphcnn.config import PassportConfig
from graphcnn import modeling as modeling, optimization as optimization


def get_key_value_model(v, adj, input_text, is_training, num_class_key, num_class_value, init_checkpoint,
                        global_step, sess=None, config=PassportConfig()):

    current_V = tf.keras.layers.Concatenate()([v, input_text])

    layer1 = make_dropout_layer(current_V, is_training, name='key_layer1_dropout')

    layer2 = make_graphcnn_layer(layer1, adj, config.graphcnn_key_layer,
                                     is_training, global_step, name="key_layer2")

    layer2 = make_dropout_layer(layer2, is_training,name='key_layer2_dropout')

    #key_layer3 = make_graphcnn_layer(key_layer2, adj, config.graphcnn_key_layer*3//4,
    #                                 is_training, global_step, name='key_layer3')

    #key_layer3 = make_dropout_layer(key_layer3, is_training, name='key_layer3_dropout')

    #key_layer4 = make_graphcnn_layer(key_layer3, adj, config.graphcnn_key_layer*2//4,
    #                                 is_training, global_step, name="key_layer4")

    #key_layer4 = make_dropout_layer(key_layer4, is_training, name='key_layer4_dropout')

    output_key = make_graphcnn_layer(layer2, adj,
                                     num_class_key, is_training, global_step,
                                     name='final_key', with_bn=False,
                                     with_act_func=False)

    value_layer2 = make_graphcnn_layer(tf.concat([layer2, current_V],axis=-1), adj, config.graphcnn_value_layer,
                                       is_training, global_step, name='value_layer2')

    value_layer2 = make_dropout_layer(value_layer2, is_training, name='value_layer2_dropout')

    value_layer3 = make_graphcnn_layer(value_layer2, adj, config.graphcnn_key_layer*3//4,
                                       is_training, global_step, name='value_layer3')

    value_layer3 = make_dropout_layer(value_layer3, is_training, name='value_layer3_dropout')

    value_layer4 = make_graphcnn_layer(value_layer3, adj, config.graphcnn_key_layer*2//4,
                                       is_training, global_step, name='value_layer4')

    value_layer4 = make_dropout_layer(value_layer4, is_training, name='value_layer4_dropout')

    output_value = make_graphcnn_layer(value_layer4, adj,
                                       num_class_value, is_training, global_step,
                                       name='final_value', with_bn=False,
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

    return output_key, output_value



def model_fn_builder(num_features, num_class_key, num_class_value, init_checkpoint, learning_rate,
                     num_train_steps, num_warmup_steps, use_tpu, config=PassportConfig(), is_key=False):
    """Returns `model_fn` closure for TPUEstimator."""

    def model_fn(features, labels, mode, params):  # pylint: disable=unused-argument
        """The `model_fn` for TPUEstimator."""

        tf.logging.info("*** Features ***")
        for name in sorted(features.keys()):
            tf.logging.info("  name = %s, shape = %s" % (name, features[name].shape))

        input_text = tf.reshape(features['input_text'], (1, -1, config.max_features))
        v = tf.reshape(features['v'], (1, -1, num_features))
        adj = features['adj']
        lb_key = features['lb_key']
        lb_value = features['lb_value']
        m_key = features['m_key']
        m_value = features["m_value"]
        m_key_f = features["m_key_f"]
        m_value_f = features['m_value_f']

        shape = features['shape'][0]
        adj = tf.reshape(adj, [1, tf.cast(shape[-1], tf.int32), config.egde, tf.cast(shape[-1], tf.int32)])

        is_training = tf.constant(mode == tf.estimator.ModeKeys.TRAIN, tf.bool)
        global_step = tf.Variable(0, name='global_step', trainable=False)

        output_key, output_value = get_key_value_model(v, adj, input_text, is_training, num_class_key, num_class_value,
                                                       init_checkpoint, global_step)

        lb_key = tf.cast(lb_key, tf.int64)

        lb_value = tf.cast(lb_value, tf.int64)

        weights_key = 0.5 * tf.cast(tf.equal(lb_key, 0), tf.float32) \
                      + 2.0 * tf.cast(tf.logical_not(tf.equal(lb_key, 0)), tf.float32)

        weights_value = 0.5 * tf.cast(tf.equal(lb_value, 0), tf.float32) \
                        + 2.0 * tf.cast(tf.logical_not(tf.equal(lb_value, 0)), tf.float32)

        key_cross_entropy = tf.losses.sparse_softmax_cross_entropy(logits=output_key,
                                                                   labels=lb_key,
                                                                   weights=weights_key + 2.0 * m_key_f)

        value_cross_entropy = tf.losses.sparse_softmax_cross_entropy(logits=output_value,
                                                                     labels=lb_value,
                                                                     weights=weights_value + 2.0 * m_value_f)

        loss = tf.cond(tf.cast(is_key,tf.bool), lambda :10.0* tf.reduce_mean(key_cross_entropy) + tf.reduce_mean(value_cross_entropy),
                            lambda : tf.reduce_mean(value_cross_entropy))

        if mode == tf.estimator.ModeKeys.TRAIN:
            tvars = tf.trainable_variables()
            print(tvars)
            if is_key:
                train_op = optimization.create_optimizer(
                    loss, learning_rate, num_train_steps, num_warmup_steps,tvars) #[x for x in tvars if 'key' in str(x)])
            else:
                train_op = optimization.create_optimizer(
                    loss, learning_rate, num_train_steps, num_warmup_steps, [x for x in tvars if 'value' in str(x)])

            output_spec = tf.estimator.EstimatorSpec(mode=mode,
                                                     loss=loss,
                                                     train_op=train_op)

        elif mode == tf.estimator.ModeKeys.EVAL:

            def metric_fn(output_value, labels_value, m_value, output_key, labels_key, m_key):

                """Computes the loss and accuracy of the model."""

                # masked_value_probs = tf.reshape(output_value, [-1, output_value.shape[-1]])

                value_predictions = tf.argmax(output_value, axis=-1, output_type=tf.int32)

                masked_value_predictions = tf.reshape(value_predictions, [-1])

                masked_value_label = tf.reshape(labels_value, [-1])

                masked_value_weights = tf.reshape(m_value, [-1])

                masked_value_accuracy = tf.metrics.accuracy(

                    labels=masked_value_label,

                    predictions=masked_value_predictions,

                    weights=masked_value_weights)

                masked_value_precision = {"value_precision_at_%d" % i: tf.metrics.precision_at_k(

                    labels=tf.expand_dims(labels_value, axis=-1),

                    predictions=output_value,

                    k=1,

                    # weights=m_value,

                    class_id=i,

                ) for i in range(num_class_value)}

                masked_value_recall = {"value_recall_at_%d" % i: tf.metrics.recall_at_k(

                    labels=tf.expand_dims(labels_value, axis=-1),

                    predictions=output_value,

                    k=1,

                    # weights=m_value,

                    class_id=i,

                ) for i in range(num_class_value)}

                # masked_key_probs = tf.reshape(output_key, [-1, output_key.shape[-1]])

                key_predictions = tf.argmax(output_key, axis=-1, output_type=tf.int32)

                masked_key_predictions = tf.reshape(key_predictions, [-1])

                masked_key_label = tf.reshape(labels_key, [-1])

                masked_key_weights = tf.reshape(m_key, [-1])

                masked_key_accuracy = tf.metrics.accuracy(

                    labels=masked_key_label,

                    predictions=masked_key_predictions,

                    weights=masked_key_weights)

                masked_key_precision = {"key_precision_at_%d" % i: tf.metrics.precision_at_k(

                    labels=tf.expand_dims(labels_key, axis=-1),

                    predictions=output_key,

                    k=1,

                    # weights=m_key,

                    class_id=i,

                ) for i in range(num_class_key)}

                masked_key_recall = {"key_recall_at_%d" % i: tf.metrics.recall_at_k(

                    labels=tf.expand_dims(labels_key, axis=-1),

                    predictions=output_key,

                    k=1,

                    # weights=m_key,

                    class_id=i,

                ) for i in range(num_class_key)}

                print(type(masked_value_precision), type(masked_value_recall), type(masked_key_precision),
                      type(masked_key_recall))

                acc = {

                    "masked_key_accuracy": masked_key_accuracy,

                    "masked_value_accuracy": masked_value_accuracy,

                }

                return {**acc, **masked_value_precision, **masked_key_precision, **masked_value_recall,
                        **masked_key_recall}

            eval_metrics = metric_fn(output_value, lb_value, m_value, output_key, lb_key, m_key)

            output_spec = tf.estimator.EstimatorSpec(

                mode=mode,

                loss=loss,

                eval_metric_ops=eval_metrics,

            )
        elif mode == tf.estimator.ModeKeys.PREDICT:
            predictions = {'key': output_key, 'value': output_value}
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
            'v': tf.VarLenFeature(tf.float32),
            'v_s': tf.VarLenFeature(tf.int64),
            'adj': tf.VarLenFeature(tf.float32),
            'adj_s': tf.VarLenFeature(tf.int64),
            'lb_key': tf.VarLenFeature(tf.float32),
            'lb_key_s': tf.VarLenFeature(tf.int64),
            'lb_value': tf.VarLenFeature(tf.float32),
            'lb_value_s': tf.VarLenFeature(tf.int64),
            'mark_key': tf.VarLenFeature(tf.float32),
            'mark_key_s': tf.VarLenFeature(tf.int64),
            'mark_value': tf.VarLenFeature(tf.float32),
            'mark_value_s': tf.VarLenFeature(tf.int64),
            'mark_key_focus': tf.VarLenFeature(tf.float32),
            'mark_key_focus_s': tf.VarLenFeature(tf.int64),
            'mark_value_focus': tf.VarLenFeature(tf.float32),
            'mark_value_focus_s': tf.VarLenFeature(tf.int64),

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

    v = tf.sparse_tensor_to_dense(tf.cast(data_parsed['v'], tf.float32))
    v_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['v_s'], tf.int64))

    adj = tf.sparse_tensor_to_dense(tf.cast(data_parsed['adj'], tf.float32))
    adj_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['adj_s'], tf.int64))

    label_key = tf.sparse_tensor_to_dense(tf.cast(data_parsed['lb_key'], tf.float32))
    label_key_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['lb_key_s'], tf.int64))

    label_value = tf.sparse_tensor_to_dense(tf.cast(data_parsed['lb_value'], tf.float32))
    label_value_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['lb_value_s'], tf.int64))

    mark_key = tf.sparse_tensor_to_dense(tf.cast(data_parsed['mark_key'], tf.float32))
    mark_key_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['mark_key_s'], tf.int64))

    mark_value = tf.sparse_tensor_to_dense(tf.cast(data_parsed['mark_value'], tf.float32))
    mark_value_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['mark_value_s'], tf.int64))

    mark_key_focus = tf.sparse_tensor_to_dense(tf.cast(data_parsed['mark_key_focus'], tf.float32))
    mark_key_focus_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['mark_key_focus_s'], tf.int64))

    mark_value_focus = tf.sparse_tensor_to_dense(tf.cast(data_parsed['mark_value_focus'], tf.float32))
    mark_value_focus_shape = tf.sparse_tensor_to_dense(tf.cast(data_parsed['mark_value_focus_s'], tf.int64))

    features = {}

    features['input_text'] = tf.cast(tf.reshape(emb_v, emb_v_shape), tf.float32)
    features['v'] = tf.cast(tf.reshape(v, v_shape), tf.float32)
    features['adj'] = tf.cast(tf.reshape(adj, adj_shape), tf.float32)
    features['lb_key'] = tf.cast(tf.reshape(label_key, label_key_shape), tf.int32)
    features['lb_value'] = tf.cast(tf.reshape(label_value, label_value_shape), tf.int32)
    features['m_key'] = tf.cast(tf.reshape(mark_key, mark_key_shape), tf.float32)
    features["m_value"] = tf.cast(tf.reshape(mark_value, mark_value_shape), tf.float32)
    features["m_key_f"] = tf.cast(tf.reshape(mark_key_focus, mark_key_focus_shape), tf.float32)
    features['m_value_f'] = tf.cast(tf.reshape(mark_value_focus, mark_value_focus_shape), tf.float32)
    features['shape'] = adj_shape
    return features


def make_batchnorm_layer(current_V, is_training, global_step):
    current_V = layers.make_bn(
        current_V, is_training, num_updates=global_step)
    return current_V


# Equivalent to 0-hop filter
def make_embedding_layer(current_V, no_filters, is_training, global_step, name=None, with_bn=True, with_act_func=True):
    with tf.variable_scope(name, default_name='Embed') as scope:
        current_V = layers.make_embedding_layer(
            current_V, no_filters)
        if with_bn:
            current_V = make_batchnorm_layer(current_V, is_training, global_step)
        if with_act_func:
            current_V = tf.nn.relu(current_V)
    return current_V


def make_dropout_layer(current_V, is_training, keep_prob=0.5, name=None):
    with tf.variable_scope(name, default_name='Dropout') as scope:
        current_V = tf.cond(is_training, lambda: tf.nn.dropout(
            current_V, keep_prob=keep_prob), lambda: (current_V))
    return current_V


def make_graphcnn_layer(current_V, current_A, no_filters, is_training, global_step, name=None, with_bn=True,
                        with_act_func=True):
    with tf.variable_scope(name, default_name='Graph-CNN') as scope:
        current_V = layers.make_graphcnn_layer(current_V, current_A, no_filters)
        if with_bn:
            current_V = make_batchnorm_layer(current_V, is_training, global_step)
        if with_act_func:
            current_V = tf.nn.relu(current_V)

    return current_V
