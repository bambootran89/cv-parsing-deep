__author__ = 'Bamboo'

from graphcnn.data_accessor import DataAccessor
from graphcnn.model.graph_cnn import model_fn_builder, input_fn_builder
import tensorflow as tf
import os
from graphcnn.embedding import Word2VecModel
from graphcnn.embedding import Tfidfmodel
import numpy as np
from sklearn.externals import joblib
from graphcnn.utility.md_config import MdConfig
flags = tf.flags
FLAGS = flags.FLAGS

config = MdConfig({
    'output_dir': 'data/output',
    "init_checkpoint": "data/output",
    "train_dataset": "data/dataset_train_sum.json",
    "val_dataset": "data/dataset_val_sum.json",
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

flags.DEFINE_bool("do_eval", False, "Whether to run eval on the dev set.")

flags.DEFINE_integer("batch_size", 1, "Total batch size for training.")
flags.DEFINE_float("num_train_epochs", 50,
                           "Total number of training epochs to perform.")

flags.DEFINE_float(
            "warmup_proportion", 0.1,
            "Proportion of training to perform linear learning rate warmup for. "
            "E.g., 0.1 = 10% of training.")

flags.DEFINE_float("learning_rate", 5e-5, "The initial learning rate for Adam.")

flags.DEFINE_integer("iterations_per_loop", 100,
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

    if not FLAGS.do_train and not FLAGS.do_eval:
        raise ValueError("At least one of `do_train` or `do_eval` must be True.")


    tf.gfile.MakeDirs(FLAGS.output_dir)

    tpu_cluster_resolver = None
    if FLAGS.use_tpu and FLAGS.tpu_name:
        tpu_cluster_resolver = tf.contrib.cluster_resolver.TPUClusterResolver(
            FLAGS.tpu_name, zone=FLAGS.tpu_zone, project=FLAGS.gcp_project)
    is_per_host = tf.contrib.tpu.InputPipelineConfig.PER_HOST_V2

    config = tf.ConfigProto()
    save_checkpoints_steps = len(trainset)
    iterations_per_loop = len(trainset)

    num_train_steps = None
    num_warmup_steps = None

    if FLAGS.do_train:
        num_train_steps = int(
            len(trainset) / FLAGS.batch_size * FLAGS.num_train_epochs)
        num_warmup_steps = int(num_train_steps * FLAGS.warmup_proportion)

    run_config = tf.contrib.tpu.RunConfig(
        cluster=tpu_cluster_resolver,
        master=FLAGS.master,
        model_dir=FLAGS.output_dir,
        save_checkpoints_steps=save_checkpoints_steps,
        tpu_config=tf.contrib.tpu.TPUConfig(
            iterations_per_loop=iterations_per_loop,
            num_shards=FLAGS.num_tpu_cores,
            per_host_input_for_training=is_per_host),
        log_step_count_steps=25,
        session_config=config)


    model_fn = model_fn_builder(
        num_features=num_features,
        num_class_key=param['num_class_key'],
        num_class_value=param['num_class_value'],
        init_checkpoint=FLAGS.init_checkpoint,
        learning_rate=FLAGS.learning_rate,
        num_train_steps=num_train_steps,
        num_warmup_steps=num_warmup_steps,
        use_tpu=FLAGS.use_tpu,
    )

    # If TPU is not available, this will fall back to normal Estimator on CPU
    # or GPU.
    estimator = tf.contrib.tpu.TPUEstimator(
        use_tpu=FLAGS.use_tpu,
        model_fn=model_fn,
        config=run_config,
        train_batch_size=FLAGS.batch_size,
        eval_batch_size=FLAGS.batch_size,
        predict_batch_size=FLAGS.batch_size)

    train_input_fn = input_fn_builder(
        input_files=trainset,
        is_training=True,
        num_cpu_threads=10
    )

    eval_input_fn = input_fn_builder(
        input_files=testset,
        is_training=False,
        num_cpu_threads=10,
    )

    if FLAGS.do_train:
        tf.logging.info("***** Running training *****")
        tf.logging.info("  Batch size = %d", FLAGS.batch_size)

        # hooks = [hvd.BroadcastGlobalVariablesHook(0)]
        for n in range(int(FLAGS.num_train_epochs)):
            train_spec = tf.estimator.TrainSpec(input_fn=train_input_fn)
            eval_spec = tf.estimator.EvalSpec(input_fn=eval_input_fn)
            result = tf.estimator.train_and_evaluate(estimator, train_spec, eval_spec)
            print(result)

        #estimator.train(input_fn=train_input_fn, max_steps=num_train_steps, )  # hooks=hooks)
        #result = estimator.evaluate(
        #    input_fn=eval_input_fn, steps=len(testset), )  # hooks=hooks)

        #output_eval_file = os.path.join(FLAGS.output_dir, "eval_results.txt")
        #with tf.gfile.GFile(output_eval_file, "w") as writer:
        #    tf.logging.info("***** Eval results *****")
        #    for key in sorted(result.keys()):
        #        tf.logging.info("  %s = %s", key, str(result[key]))
        #        writer.write("%s = %s\n" % (key, str(result[key])))

    if FLAGS.do_eval:
        tf.logging.info("***** Running evaluation *****")
        tf.logging.info("  Batch size = %d", FLAGS.batch_size)
        # hooks = [hvd.BroadcastGlobalVariablesHook(0)]

        result = estimator.evaluate(
            input_fn=eval_input_fn, steps=len(testset), )  # hooks=hooks)

        output_eval_file = os.path.join(FLAGS.output_dir, "eval_results.txt")
        with tf.gfile.GFile(output_eval_file, "w") as writer:
            tf.logging.info("***** Eval results *****")
            for key in sorted(result.keys()):
                tf.logging.info("  %s = %s", key, str(result[key]))
                writer.write("%s = %s\n" % (key, str(result[key])))
