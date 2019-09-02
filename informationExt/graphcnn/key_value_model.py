__author__ = 'Bamboo'

from graphcnn.data_accessor import DataAccessor
from graphcnn.model.graph_cnn import model_fn_builder, input_fn_builder
import tensorflow as tf
import os
from graphcnn.config import PassportConfig
from graphcnn.embedding import OurWord2Vec
from pyvi import ViTokenizer
import gensim
from graphcnn.tune import BestExporter, _acc_bigger, serving_input_receiver_fn

import numpy as np
from graphcnn.utility.md_config import MdConfig
from embeddings import GloveEmbedding, KazumaCharEmbedding

flags = tf.flags
FLAGS = flags.FLAGS

config = MdConfig({
    'output_dir': 'data/output',
    "init_checkpoint": "data/output",
    "train_dataset": "data/dataset_train_sum.json",
    "val_dataset": "data/dataset_test_sum.json",
    "classes": "data/classes_sum.json",
    'vn_embedding': 'embedding/baomoi.window2.vn.model.bin',
    'en_embedding': "embedding/GoogleNews-vectors-negative300.bin",
    'unknown_address': 'embedding/unknown_address.npy',
    'unknown_exp': 'embedding/unknown_exp.npy',
    'unknown_skill': 'embedding/unknown_skill.npy'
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

flags.DEFINE_bool("do_train", False, "Whether to run training.")

flags.DEFINE_bool("do_test", False, "Whether to run eval on the dev set.")

flags.DEFINE_integer("batch_size", 1, "Total batch size for training.")
flags.DEFINE_float("num_train_epochs", 100,
                   "Total number of training epochs to perform.")

flags.DEFINE_float(
    "warmup_proportion", 0.15,
    "Proportion of training to perform linear learning rate warmup for. "
    "E.g., 0.1 = 10% of training.")

flags.DEFINE_float("learning_rate", 1e-4, "The initial learning rate for Adam.")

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

    daiichidataAccessor = DataAccessor(path_list_train=FLAGS.train_dataset, path_list_val=FLAGS.val_dataset, \
                                       path_list_classes=FLAGS.classes)

    #wv_paths = [config.get_path('en_embedding')]
    oov = None

    tokenizers = [None, None]
    #embedding = None

    embedding = OurWord2Vec([(GloveEmbedding(), 300), (KazumaCharEmbedding(), 100)],
                            PassportConfig().max_seq_l,
                            method='concat',
                            oov=oov,
                            tokenizers=tokenizers)

    trainset, testset, classes_tag = daiichidataAccessor.preprocess(embedding)
    import os
    import numpy as np

    train_sizes = np.array([os.path.getsize(i) for i in trainset]) < 1000
    test_sizes = np.array([os.path.getsize(i) for i in testset]) < 1000

    trainset = [trainset[i] for i in range(len(trainset)) if not train_sizes[i]]
    testset = [testset[i] for i in range(len(testset)) if not test_sizes[i]]

    param = dict()

    param['num_class_tag'] = len(classes_tag)

    tf.logging.set_verbosity(tf.logging.INFO)

    if not FLAGS.do_train and not FLAGS.do_test:
        raise ValueError("At least one of `do_train` or `do_test` must be True.")

    tf.gfile.MakeDirs(FLAGS.output_dir)

    tpu_cluster_resolver = None
    if FLAGS.use_tpu and FLAGS.tpu_name:
        tpu_cluster_resolver = tf.contrib.cluster_resolver.TPUClusterResolver(
            FLAGS.tpu_name, zone=FLAGS.tpu_zone, project=FLAGS.gcp_project)
    is_per_host = tf.contrib.tpu.InputPipelineConfig.PER_HOST_V2

    tfconfig = tf.ConfigProto()
    tfconfig.gpu_options.allocator_type = 'BFC'
    tfconfig.gpu_options.allow_growth = True
    tfconfig.gpu_options.per_process_gpu_memory_fraction = 0.95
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
        session_config=tfconfig)

    model_fn = model_fn_builder(
        num_tag=param['num_class_tag'],
        init_checkpoint=FLAGS.init_checkpoint,
        learning_rate=FLAGS.learning_rate,
        num_train_steps=num_train_steps,
        num_warmup_steps=num_warmup_steps,
    )

    # If TPU is not available, this will fall back to normal Estimator on CPU
    # or GPU.
    estimator_tag = tf.estimator.Estimator(
        model_fn=model_fn,
        config=run_config,
        params={"batch_size": FLAGS.batch_size,
                "iterations_per_loop": int(FLAGS.num_train_epochs),
                'global_step_offset': 900000  # max to reset tune
                })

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

        _exporter = BestExporter(
            name="best_value_exporter",
            serving_input_receiver_fn=serving_input_receiver_fn,
            compare_fn=_acc_bigger,
            exports_to_keep=1, flags=FLAGS)

        value_eval_spec = tf.estimator.EvalSpec(
            input_fn=eval_input_fn,
            steps=None,
            exporters=_exporter,
            start_delay_secs=0,
            throttle_secs=5)

        train_spec = tf.estimator.TrainSpec(input_fn=train_input_fn)
        tf.estimator.train_and_evaluate(estimator_tag, train_spec, value_eval_spec)

    if FLAGS.do_test:
        tf.logging.info("***** Running evaluation *****")
        tf.logging.info("  Batch size = %d", FLAGS.batch_size)
        # hooks = [hvd.BroadcastGlobalVariablesHook(0)]

        result = estimator_tag.evaluate(
            input_fn=eval_input_fn, steps=len(testset), )  # hooks=hooks)

        output_eval_file = os.path.join(FLAGS.output_dir, "eval_results.txt")
        with tf.gfile.GFile(output_eval_file, "w") as writer:
            tf.logging.info("***** Eval results *****")
            for key in sorted(result.keys()):
                tf.logging.info("  %s = %s", key, str(result[key]))
                writer.write("%s = %s\n" % (key, str(result[key])))
