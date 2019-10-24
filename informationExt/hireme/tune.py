__author__ = 'bamboo'
import tensorflow as tf
import tensorflow.logging as logging
import glob
import shutil
import os
from hireme.config import EnConfig, VnConfig


def serving_input_receiver_fn(system_config):
    feature_spec = {
        'adj': tf.placeholder(dtype=tf.float32, shape=[None, None, system_config.egde, None], name='input_adj'),

        'input_text': tf.placeholder(dtype=tf.float32, shape=[None, None, system_config.max_features],
                                     name='input_emb_vertices'),
        'vis_v': tf.placeholder(dtype=tf.float32, shape=[None, system_config.max_visual_size],
                                     name='visual_vertices'),

        'seq_l': tf.placeholder(dtype=tf.int32, shape=[None, None],
                                name='seq_l'),
        'lb_tag': tf.placeholder(dtype=tf.float32, shape=[None, None], name='lb_tag'),
        'shape': tf.placeholder(tf.int32, shape=(1, 4))
    }

    return tf.estimator.export.ServingInputReceiver(receiver_tensors=feature_spec,
                                                    features=feature_spec)


def en_serving_input_receiver_fn():
    system_config = EnConfig()
    return serving_input_receiver_fn(system_config)


def vn_serving_input_receiver_fn():
    system_config = VnConfig()
    return serving_input_receiver_fn(system_config)


class BestExporter(tf.estimator.BestExporter):
    def __init__(self, name, \
                 receiver_fn, \
                 compare_fn, \
                 exports_to_keep,
                 flags):
        self.flags = flags

        super(BestExporter, self).__init__(name=name, \
                                           serving_input_receiver_fn=receiver_fn, \
                                           compare_fn=compare_fn, \
                                           exports_to_keep=exports_to_keep)

    def export(self, estimator, export_path, checkpoint_path, eval_result,
               is_the_final_export):
        logging.info("CUONG {}".format(export_path))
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
            for f in ["%s/checkpoint" % self.flags.output_dir] + glob.glob(checkpoint_path + "*"):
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


def _acc_bigger(best_eval_result, current_eval_result):
    _tag = 'masked_tag_accuracy'
    if not best_eval_result or _tag not in best_eval_result:
        raise ValueError(
            'best_eval_result cannot be empty or no loss is found in it.')

    if not current_eval_result or _tag not in best_eval_result:
        raise ValueError(
            'current_eval_result cannot be empty or no loss is found in it.')

    def f_metric(values):
        s = 0
        for v in values:
            s += 1.0 / len(values) / (v + 1e-6)
        return 1.0 / s

    return f_metric([best_eval_result[_tag]]) \
           < f_metric([current_eval_result[_tag]])
