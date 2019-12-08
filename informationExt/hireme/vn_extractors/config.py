params = {
           'optim': 'wadam',
            'lr': 1e-3,
            'beta1': 0.5,
            'beta2': 0.9,
            'model_path': 'models',
            'model_num':-1,
            'epochs': 300,
            'batchsize':32,
            'vn_embedding':"/home/cuongth/cv-parsing-deep/embedding/baomoi.window2.vn.model.magnitude"
        }
params.update({"dropout": 0.35,
                "layer_num": 1,
                "hidden_size": 40,
                'sequence_lengths': 30,
                'emb_dim': 300,
                })
