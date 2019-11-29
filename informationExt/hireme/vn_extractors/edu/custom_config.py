from hireme.vn_extractors.config import params
import copy

id_to_iob = {0: "O",
             1: "B-school",
             2: "I-school",
             3: "B-major",
             4: "I-major",
             5: "B-degree",
             6: "I-degree",
             7: "B-level",
             8: "I-level",
             9: "B-year",
             10: "I-year",
             }

iob_to_id = {v: k for k, v in id_to_iob.items()}
num_tagger = len(id_to_iob)


def get_params():
    pars = copy.deepcopy(params)
    pars.update({
        'num_tagger': num_tagger,
        'test_rate': 0.2,
        'tokenizer': None,
        'random_seed': 0,
        'model_path': 'edu/models',
        'id_to_iob': id_to_iob,
        'iob_to_id': iob_to_id,
        'epochs': 300,
        'hidden_size': 64,
        'lr': 1e-3,
        'beta1': 0.5,
        'beta2': 0.99,
        'model_num': -1,
        'sequence_lengths': 25,
        'emb_dim': 400,
    })

    return pars