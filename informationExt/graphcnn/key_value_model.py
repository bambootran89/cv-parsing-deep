__author__ = 'Bamboo'

from graphcnn.data_accessor import DataAccessor
from graphcnn.model.graph_cnn import model_fn_builder, input_fn_builder
import tensorflow as tf
import os
import tensorflow.logging as logging
from graphcnn.embedding import Word2VecModel
from graphcnn.embedding import Tfidfmodel
import shutil
import glob
import re

import numpy as np
from sklearn.externals import joblib
from graphcnn.utility.md_config import MdConfig
flags = tf.flags
FLAGS = flags.FLAGS
from graphcnn.config import PassportConfig

config = MdConfig({
    'output_dir': 'data/output',
    "init_checkpoint": "data/output",
    "train_dataset": "data/dataset_train_sum.json",
    "val_dataset": "data/dataset_test_sum.json",
    "classes": "data/classes_sum.json",
    'tfidf':"data/tfidf_tokenizer.joblib",
    'vocab':"data/vocabs.npy"
})
## Required parameters

flags.DEFINE_string(
    "input_file", None,
    "Input TF example files (can be a glob or comma separated).")

flags.DEFINE_string(
    "output_dir", config.get_path('output_dir'),
    "The output directory where the model checkpoints will be written.")

## Other parameters
flags.DEFINE_string(
    "init_checkpoint", config.get_path('init_checkpoint'),
    "Initial checkpoint (usually from a pre-trained BERT model).")

## Other parameters
flags.DEFINE_string(
    "train_dataset", config.get_path('train_dataset'),
    "train dataset")

## Other parameters
flags.DEFINE_string(
    "val_dataset", config.get_path("val_dataset"),
    "validation dataset")

## Other parameters
flags.DEFINE_string(
    "classes", config.get_path('classes'),
    "class name of key and value")
flags.DEFINE_string(
    "tfidf", config.get_path('tfidf'),
    "tfidf")

flags.DEFINE_string(
    "vocab", config.get_path('vocab'),
    "vocab")

flags.DEFINE_bool("do_train", False, "Whether to run training.")

flags.DEFINE_bool("do_test", False, "Whether to run eval on the dev set.")

flags.DEFINE_integer("batch_size", 1, "Total batch size for training.")
flags.DEFINE_float("num_train_epochs", 100,
                           "Total number of training epochs to perform.")

flags.DEFINE_float(
            "warmup_proportion", 0.2,
            "Proportion of training to perform linear learning rate warmup for. "
            "E.g., 0.1 = 10% of training.")

flags.DEFINE_float("learning_rate", 5e-5, "The initial learning rate for Adam.")

flags.DEFINE_integer("iterations_per_loop", 1,
                     "How many steps to make in each estimator call.")

flags.DEFINE_bool("use_tpu", False, "Whether to use TPU or GPU/CPU.")

tf.flags.DEFINE_string(
    "tpu_name", None,
    "The Cloud TPU to use for training. This should be either the name "
    "used when creating the Cloud TPU, or a grpc://ip.address.of.tpu:8470 "
    "url.")

tf.flags.DEFINE_string(
    "tpu_zone", None,
    "[Optional] GCE zone where the Cloud TPU is located in. If not "
    "specified, we will attempt to automatically detect the GCE project from "
    "metadata.")

tf.flags.DEFINE_string(
    "gcp_project", None,
    "[Optional] Project name for the Cloud TPU-enabled project. If not "
    "specified, we will attempt to automatically detect the GCE project from "
    "metadata.")

tf.flags.DEFINE_string("master", None, "[Optional] TensorFlow master URL.")

flags.DEFINE_integer(
    "num_tpu_cores", 8,
    "Only used if `use_tpu` is True. Total number of TPU cores to use.")

if __name__ == "__main__":

    FLAGS.output_dir

    daiichidataAccessor = DataAccessor(path_list_train=FLAGS.train_dataset, path_list_val=FLAGS.val_dataset,\
                                       path_list_classes=FLAGS.classes)

    tokenizer = joblib.load(FLAGS.tfidf)
    vocab = np.load(FLAGS.vocab,allow_pickle=True).item()

    daiichidataAccessor.load()
    trainset, testset, corpus, classes_key, classes_value, num_features = daiichidataAccessor.preprocess(tokenizer,vocab)

    param = dict()
    param['num_vertex_feature'] = num_features
    param['num_class_key'] = len(classes_key)
    param['num_class_value'] = len(classes_value)


    tf.logging.set_verbosity(tf.logging.INFO)

    if not FLAGS.do_train and not FLAGS.do_test:
        raise ValueError("At least one of `do_train` or `do_test` must be True.")


    tf.gfile.MakeDirs(FLAGS.output_dir)

    tpu_cluster_resolver = None
    if FLAGS.use_tpu and FLAGS.tpu_name:
        tpu_cluster_resolver = tf.contrib.cluster_resolver.TPUClusterResolver(
            FLAGS.tpu_name, zone=FLAGS.tpu_zone, project=FLAGS.gcp_project)
    is_per_host = tf.contrib.tpu.InputPipelineConfig.PER_HOST_V2

    config = tf.ConfigProto()
    save_checkpoints_steps = len(trainset)


    num_train_steps = None
    num_warmup_steps = None

    if FLAGS.do_train:
        num_train_steps = int(
            len(trainset) / FLAGS.batch_size * FLAGS.num_train_epochs)
        num_warmup_steps = int(num_train_steps * FLAGS.warmup_proportion)

    run_config = tf.estimator.RunConfig(
        model_dir=FLAGS.output_dir,
        save_checkpoints_steps=save_checkpoints_steps,
        log_step_count_steps=25,
        keep_checkpoint_max=1,
        session_config=config)


    model_fn_key = model_fn_builder(
        num_features=num_features,
        num_class_key=param['num_class_key'],
        num_class_value=param['num_class_value'],
        init_checkpoint=FLAGS.init_checkpoint,
        learning_rate=FLAGS.learning_rate,
        num_train_steps=num_train_steps,
        num_warmup_steps=num_warmup_steps,
        use_tpu=FLAGS.use_tpu,
        is_key = True

    )
    model_fn_value = model_fn_builder(
        num_features=num_features,
        num_class_key=param['num_class_key'],
        num_class_value=param['num_class_value'],
        init_checkpoint=FLAGS.init_checkpoint,
        learning_rate=FLAGS.learning_rate,
        num_train_steps=num_train_steps,
        num_warmup_steps=num_warmup_steps,
        use_tpu=FLAGS.use_tpu,
        is_key = False
    )

    # If TPU is not available, this will fall back to normal Estimator on CPU
    # or GPU.
    estimator_key = tf.estimator.Estimator(
        model_fn=model_fn_key,
        config=run_config,
        params={"batch_size":FLAGS.batch_size,"iterations_per_loop":int(FLAGS.num_train_epochs//2)})

    estimator_value = tf.estimator.Estimator(
        model_fn=model_fn_value,
        config=run_config,
        params={"batch_size": FLAGS.batch_size, "iterations_per_loop": int(FLAGS.num_train_epochs)})

    train_input_fn = input_fn_builder(
        input_files=trainset,
        is_training=True,
        num_cpu_threads=10
    )

    eval_input_fn = input_fn_builder(
        input_files=testset,
        is_training=False,
        num_cpu_threads=10
    )

    if FLAGS.do_train:
        tf.logging.info("***** Running training *****")
        tf.logging.info("  Batch size = %d", FLAGS.batch_size)


        class BestExporter(tf.estimator.BestExporter):

            def export(self, estimator, export_path, checkpoint_path, eval_result,
                       is_the_final_export):
                logging.info("CUONG {}".format(export_path) )
                if self._best_eval_result is None or \
                        self._compare_fn(self._best_eval_result, eval_result):
                    logging.info(
                        'Exporting a better model ({} instead of {})...'.format(
                            eval_result, self._best_eval_result))

                    result = self._saved_model_exporter.export(
                        estimator, export_path, checkpoint_path, eval_result,
                        is_the_final_export)
                    self._best_eval_result = eval_result
                    self._garbage_collect_exports(export_path)
                    logging.info(
                        'checking ({} instead)...'.format(
                            checkpoint_path))
                    for f in ["%s/checkpoint" % FLAGS.output_dir] + glob.glob(checkpoint_path+"*"):
                        source = f
                        destination = "%s/%s" % (export_path, f.split("/")[-1])
                        shutil.copyfile(source, destination)

                    ckpt = tf.train.get_checkpoint_state(checkpoint_dir=export_path)

                    for f in glob.glob("%s/model.ckpt*" % export_path):
                        if ckpt.model_checkpoint_path not in f:
                            os.remove(f)
                    return result
                else:
                    logging.info(
                        'Keeping the current best model ({} instead of {}).'.format(
                            self._best_eval_result, eval_result))

        def _key_acc_bigger(best_eval_result, current_eval_result):
            default_key = 'masked_key_accuracy'
            if not best_eval_result or default_key not in best_eval_result:
                raise ValueError(
                    'best_eval_result cannot be empty or no loss is found in it.')

            if not current_eval_result or default_key not in current_eval_result:
                raise ValueError(
                    'current_eval_result cannot be empty or no loss is found in it.')

            return best_eval_result[default_key] < current_eval_result[default_key]

        def _value_acc_bigger(best_eval_result, current_eval_result):
            default_key = 'masked_value_accuracy'
            if not best_eval_result or default_key not in best_eval_result:
                raise ValueError(
                    'best_eval_result cannot be empty or no loss is found in it.')

            if not current_eval_result or default_key not in current_eval_result:
                raise ValueError(
                    'current_eval_result cannot be empty or no loss is found in it.')

            return best_eval_result[default_key] < current_eval_result[default_key]


        def serving_input_receiver_fn():
            system_config = PassportConfig()

            feature_spec = {
                'v':tf.placeholder(dtype=tf.float32, shape=[None, None, num_features], name='input_vertices'),

                'adj':tf.placeholder(dtype=tf.float32, shape=[None, None, system_config.egde, None], name='input_adj'),

                'input_text':tf.placeholder(dtype=tf.float32, shape=[None, None, system_config.max_features],
                                             name='input_emb_vertices'),
                'lb_key': tf.placeholder(dtype=tf.float32, shape=[None, None], name='lb_key'),
                'lb_value': tf.placeholder(dtype=tf.float32, shape=[None, None], name='lb_value'),
                'm_key': tf.placeholder(dtype=tf.float32, shape=[None, None], name='m_key'),
                'm_value': tf.placeholder(dtype=tf.float32, shape=[None, None], name='m_value'),
                'm_key_f': tf.placeholder(dtype=tf.float32, shape=[None, None], name='m_key_f'),
                'm_value_f': tf.placeholder(dtype=tf.float32, shape=[None, None], name='m_value_f'),
                'shape':tf.placeholder(tf.int32, shape=(1,4))
            }

            return tf.estimator.export.ServingInputReceiver(receiver_tensors=feature_spec,
                                                            features=feature_spec)

        key_exporter = BestExporter(
            name="best_key_exporter",
            serving_input_receiver_fn=serving_input_receiver_fn,
            compare_fn=_key_acc_bigger,
            exports_to_keep=1)

        key_eval_spec = tf.estimator.EvalSpec(
            input_fn=eval_input_fn,
            steps=None,
            exporters=key_exporter,
            start_delay_secs=0,
            throttle_secs=5)

        value_exporter = BestExporter(
            name="best_value_exporter",
            serving_input_receiver_fn=serving_input_receiver_fn,
            compare_fn=_value_acc_bigger,
            exports_to_keep=1)

        value_eval_spec = tf.estimator.EvalSpec(
            input_fn=eval_input_fn,
            steps=None,
            exporters=value_exporter,
            start_delay_secs=0,
            throttle_secs=5)

        train_spec = tf.estimator.TrainSpec(input_fn=train_input_fn)

        # hooks = [hvd.BroadcastGlobalVariablesHook(0)]

        #tf.estimator.train_and_evaluate(estimator_key, train_spec, key_eval_spec)
        '''
        for f in glob.glob("%s/%s/*" % (FLAGS.output_dir, "export/best_key_exporter")):
            source = f
            try:
                destination = "%s/%s" % (FLAGS.output_dir, f.split("/")[-1])
                shutil.copyfile(source, destination)
            except:
                print("ERROR: ", f)
        '''
        tf.estimator.train_and_evaluate(estimator_value, train_spec, value_eval_spec)



        #estimator.train(input_fn=train_input_fn, max_steps=num_train_steps, )  # hooks=hooks)
        #result = estimator.evaluate(
        #    input_fn=eval_input_fn, steps=len(testset), )  # hooks=hooks)

        #output_eval_file = os.path.join(FLAGS.output_dir, "eval_results.txt")
        #with tf.gfile.GFile(output_eval_file, "w") as writer:
        #    tf.logging.info("***** Eval results *****")
        #    for key in sorted(result.keys()):
        #        tf.logging.info("  %s = %s", key, str(result[key]))
        #        writer.write("%s = %s\n" % (key, str(result[key])))

    if FLAGS.do_test:
        tf.logging.info("***** Running evaluation *****")
        tf.logging.info("  Batch size = %d", FLAGS.batch_size)
        # hooks = [hvd.BroadcastGlobalVariablesHook(0)]

        result = estimator_value.evaluate(
            input_fn=eval_input_fn, steps=len(testset), )  # hooks=hooks)

        output_eval_file = os.path.join(FLAGS.output_dir, "eval_results.txt")
        with tf.gfile.GFile(output_eval_file, "w") as writer:
            tf.logging.info("***** Eval results *****")
            for key in sorted(result.keys()):
                tf.logging.info("  %s = %s", key, str(result[key]))
                writer.write("%s = %s\n" % (key, str(result[key])))
