params = {
           'optim': 'wadam',
            'lr': 1e-3,
            'beta1': 0.5,
            'beta2': 0.9,
            'model_path': 'models',
            'model_num':-1,
            'epochs': 300,
            'batchsize':32,
        }
params.update({"dropout": 0.35,
                "layer_num": 1,
                "hidden_size": 40,
                'sequence_lengths': 30,
                'emb_dim': 300,
                })
