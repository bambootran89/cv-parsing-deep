import tensorflow as tf
import re


def _safe_define(name, default_value, helper):
    try:
        if isinstance(default_value, bool):
            tf.app.flags.DEFINE_bool(name, default_value, helper)
        elif isinstance(default_value, int):
            tf.app.flags.DEFINE_integer(name, default_value, helper)
        elif isinstance(default_value, float):
            tf.app.flags.DEFINE_float(name, default_value, helper)
        elif isinstance(default_value, str):
            tf.app.flags.DEFINE_string(name, default_value, helper)
    except:
        pass


FLAGS = tf.app.flags.FLAGS


def get_regex_flag(s):
    pattern = re.compile(
        '|'.join(['{' + k + '}' for k in FLAGS.__flags.keys()]))
    return pattern.sub(lambda x: FLAGS.__flags[x.group()[1:-1]], FLAGS.__flags[s])
