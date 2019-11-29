from hireme.en_extractors.config import params
import copy

id_to_iob = {0: "O",
             1: "B-name",
             2: "I-name",
             3: "B-email",
             4: "I-email",
             5: "B-phone",
             6: "I-phone",
             7: "B-dob",
             8: "I-dob",
             9: "B-sex",
             10: "I-sex",
             11: "B-address",
             12: "I-address",
             13: "B-title",
             14: "I-title",
             }

iob_to_id = {v: k for k, v in id_to_iob.items()}
num_tagger = len(id_to_iob)


def get_params():
    pars = copy.deepcopy(params)
    pars.update({
        'num_tagger': num_tagger,
        'test_rate': 0.15,
        'tokenizer': None,
        'random_seed': 0,
        'model_path': 'info/models',
        'id_to_iob': id_to_iob,
        'iob_to_id': iob_to_id,
        'epochs': 300,
        'hidden_size': 64,
        'lr': 1e-3,
        'beta1': 0.5,
        'beta2': 0.99,
        'model_num': -1,
        'sequence_lengths': 20,
        'emb_dim': 400,
    })

    return pars