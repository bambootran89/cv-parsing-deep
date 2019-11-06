from hireme.extractors.config import params


id_to_iob = {0: "O",
             1: "B-year",
             2: "I-year",
             3: "B-campany",
             4: "I-campany",
             5: "B-title",
             6: "I-title",
             7: "B-skill",
             8: "I-skill"
             }

iob_to_id = {v: k for k, v in id_to_iob.items()}
num_tagger = len(id_to_iob)


def get_params():
    params.update({
        'num_tagger': num_tagger,
        'test_rate': 0.25,
        'tokenizer': None,
        'random_seed': 0,
        'model_path': 'exp/models',
        'id_to_iob': id_to_iob,
        'iob_to_id': iob_to_id,
        'epochs': 300,
        'hidden_size': 128,
        'lr': 1e-2,
        'beta1': 0.5,
        'beta2': 0.99,
        'model_num': -1,
        'sequence_lengths': 15,
        'emb_dim': 400,
    })

    return params