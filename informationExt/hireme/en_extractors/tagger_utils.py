from hireme.en_extractors.optimization import optim
from hireme.en_extractors.model import *
import numpy as np
import Levenshtein as lev


def sample_batch(data, start, params):
    """
    :param train_data:
    :param start:
    :return:
    """
    return data[start: start + params['batchsize']]


def make_feed_data(inputs, preprocessor, dropout, is_training=False, loc=None):
    data_inputs = []
    data_seqs = []
    tokens = []
    data_labels = []
    loc_tokens = []
    for i in range(len(inputs)):
        item = inputs[i]
        loc_item = None
        if loc:
            loc_item = loc[i]

        vec, _ , (_, seq, _, loc_seq) = preprocessor.encode(item['text'], loc=loc_item, drop_text=dropout)
        seq = ['SOS'] + seq[0] + ["EOS"]
        data_inputs.append(vec)
        data_seqs.append(len(seq))
        tokens.append(seq)
        if loc:
            loc_tokens.append([-2] + loc_seq[0] + [-3])
        input_slots = item['entities']
        data_labels.append(preprocessor.tagger_label_convertor(input_slots, seq))

    data_inputs = np.array(data_inputs)
    data_seqs = np.array(data_seqs)
    data_labels = np.array(data_labels)

    if is_training:
        indexs = np.random.choice(len(data_inputs), len(data_inputs), replace=False)
        data_inputs = data_inputs[indexs]
        data_seqs = data_seqs[indexs]
        data_labels = data_labels[indexs]
    else:
        indexs = range(len(data_inputs))

    return_tokens = []
    return_loc_tokens = []

    for index in indexs:
        return_tokens.append(tokens[index])
        if loc:
            return_loc_tokens.append(loc_tokens[index])

    return data_inputs, data_seqs, data_labels, return_tokens, return_loc_tokens


def tagger_to_pair_slot_value(tagger, org_tokens, params):
    import re
    index_start = -1
    index_to = -1
    cur_tag = ""
    r = {}

    tokens = []
    for token in org_tokens:
        tokens.append(token)

    for i in range(len(tagger)):
        tag = params['id_to_iob'][tagger[i]]

        if "B-" in tag:
            if len(cur_tag) > 0:
                try:
                    r[cur_tag] = r.get(cur_tag, []) + [" ".join(tokens[index_start:index_to + 1])]
                except:
                    r[cur_tag] = r.get(cur_tag, []) + [tokens[index_start:index_to + 1]]

            index_start = i
            index_to = i
            cur_tag = re.sub("B-", "", tag)

        elif "I-" in tag:
            if cur_tag != re.sub("I-", "", tag):
                cur_tag = ""
                index_start = -1
                index_to = -1
            else:
                index_to = i
        else:
            if len(cur_tag) > 0:
                try:
                    r[cur_tag] = r.get(cur_tag, []) + [" ".join(tokens[index_start:index_to + 1])]
                except:
                    r[cur_tag] = r.get(cur_tag, []) + [tokens[index_start:index_to + 1]]

            cur_tag = ""
            index_start = -1
            index_to = -1

    if len(cur_tag) > 0:
        try:
            r[cur_tag] = r.get(cur_tag, []) + [" ".join(tokens[index_start:index_to + 1])]
        except:
            r[cur_tag] = r.get(cur_tag, []) + [tokens[index_start:index_to + 1]]

    result = []
    for key in r:
        for item in r[key]:
            if isinstance(item, list):
                result.append((key, tuple(item)))
            else:
                result.append((key, item))

    return result


def extract_slot_value_pairs(sequence_lengths, taggers, transition_params, tokens, params):
    """
    :param sequence_lengths:
    :param taggers:
    :param transition_params:
    :param utt:
    :param params:
    :return:
    """
    slot_value_pairs = []
    for d_index in range(len(tokens)):
        logit = taggers[d_index]
        sequence_length = int(sequence_lengths[d_index])
        logit = logit[:sequence_length]  # keep only the valid steps
        if transition_params is not None:
            viterbi_seq, _ = tf.contrib.crf.viterbi_decode(logit, transition_params)
            slot_value_pairs.append(tagger_to_pair_slot_value(viterbi_seq, tokens[d_index], params))
        else:
            slot_value_pairs.append(tagger_to_pair_slot_value(taggers[d_index][:sequence_length],
                                                              tokens[d_index], params))

    return slot_value_pairs


def create_train_op(params, loss, trainable_vars):
    with tf.variable_scope('{}'.format("our_train_op", reuse=tf.AUTO_REUSE)):
        global_step = tf.train.get_or_create_global_step()
        optimizer = optim(params)
        grads, vars = zip(*optimizer.compute_gradients(loss,
                                                       var_list=trainable_vars))  # compute gradients of variables with respect to loss

        vars_rnn_index = [i for i in range(len(vars)) if "bi-gru" in vars[i].name or "bi-lstm" in vars[i].name]
        vars_rnn_name = [vars[i] for i in vars_rnn_index]
        grads_rnn = [grads[i] for i in vars_rnn_index]

        vars_other_index = sorted(set(range(len(vars))) - set(vars_rnn_index))
        vars_other_name = [vars[i] for i in vars_other_index]
        grads_other = [grads[i] for i in vars_other_index]

        grads_clip_rnn, _ = tf.clip_by_global_norm(grads_rnn, 5.0)

        train_op = optimizer.apply_gradients(zip(grads_clip_rnn + grads_other, vars_rnn_name + vars_other_name),
                                             global_step=global_step)  # gradient update operation

        if params['optim'] == 'wadam':
            # Normally the global step update is done inside of `apply_gradients`.
            # However, `AdamWeightDecayOptimizer` doesn't do this. But if you use
            # a different optimizer, you should probably take this line out.

            new_global_step = global_step + 1

            train_op = tf.group(train_op, [global_step.assign(new_global_step)])

        return train_op


def acc_f1(predicts, trues, keys=[]):
    """

    :param predicts: is a list of set, None should be removed
    :param trues: is a list of set, None should be removed
    :return:
    """
    result = {}
    predicts = [set(i) for i in predicts]
    trues = [set(i) for i in trues]

    def make_eval(ps, ts):
        acc_list = []
        precision_list = []
        recall_list = []
        for i in range(len(ts)):
            if len(ps[i])==len(ts[i])==0:
                continue
            acc_list.append(ps[i] == ts[i])
            precision_list.append(len(ps[i] & ts[i]) / (len(ps[i]) + 1e-6))
            recall_list.append(len(ps[i] & ts[i]) / (len(ts[i]) + 1e-6))
        acc = np.mean(acc_list)
        precision = np.mean(precision_list)
        recal = np.mean(recall_list)
        return {"acc": acc,
                "precision": precision,
                "recal": recal,
                "f1": 2 * precision * recal / (precision + recal)}
    for i in range(len(predicts)):
        print("predicts", predicts[i])
        print("trues", trues[i])
    result['overal'] = make_eval(predicts, trues)
    for k in keys:
        result[k] = make_eval([set(item for item in s if item[0] == k) for s in predicts],
                              [set(item for item in s if item[0] == k) for s in trues])

    return result


def levenshtein_acc_f1(predicts, trues, keys=[], threshold=0.75):
    """

    :param threshold:
    :param keys:
    :param predicts: is a list of set, None should be removed
    :param trues: is a list of set, None should be removed
    :return:
    """
    result = {}
    predicts = [set(i) for i in predicts]
    trues = [set(i) for i in trues]

    def is_equal(set1, set2):
        for item_in_set1 in set1:
            key1 = item_in_set1[0]
            value1 = item_in_set1[1]
            eq = False
            for item_in_set2 in set2:
                key2 = item_in_set2[0]
                value2 = item_in_set2[1]
                if key1 == key2 and lev.ratio(value1.lower(), value2.lower()) > threshold:
                    eq = True
                    break
            if not eq:
                return False
                break

        return True

    def union(set1, set2):
        u_set = []
        for item_in_set1 in set1:
            key1 = item_in_set1[0]
            value1 = item_in_set1[1]
            for item_in_set2 in set2:
                key2 = item_in_set2[0]
                value2 = item_in_set2[1]
                if key1 == key2 and lev.ratio(value1.lower(), value2.lower()) > 0.75:
                    u_set.append((item_in_set1, item_in_set2, lev.ratio(value1.lower(), value2.lower())))
                    break
        return u_set

    def make_eval(ps, ts):
        acc_list = []
        precision_list = []
        recall_list = []
        for i in range(len(ts)):
            if len(ps[i])==len(ts[i])==0:
                continue
            acc_list.append(is_equal(ps[i], ts[i]))
            u_set = union(ps[i], ts[i])
            precision_list.append(len(u_set) / (len(ps[i]) + 1e-6))
            recall_list.append(len(u_set) / (len(ts[i]) + 1e-6))
        acc = np.mean(acc_list)
        precision = np.mean(precision_list)
        recal = np.mean(recall_list)
        return {"acc": acc,
                "precision": precision,
                "recal": recal,
                "f1": 2 * precision * recal / (precision + recal)}

    result['overal'] = make_eval(predicts, trues)
    for k in keys:
        result[k] = make_eval([set(item for item in s if item[0] == k) for s in predicts],
                              [set(item for item in s if item[0] == k) for s in trues])

    return result