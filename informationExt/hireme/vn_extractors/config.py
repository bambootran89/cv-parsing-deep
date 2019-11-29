import os

root_dir = os.path.dirname(os.path.realpath(__file__))
params = {   
           'optim': 'wadam',
            'lr': 1e-3,
            'beta1': 0.5,
            'beta2': 0.9,
            'model_path': 'models',
            'model_num':-1,
            'epochs': 300,
            'batchsize':32,
            'wv_path': os.path.join(root_dir, os.path.join('data', os.path.join('embedding', 'wiki.vi.model.bin'))),
            'root_dir': root_dir,
            'vn_embedding':"/home/cuongth/cv-parsing-deep/embedding/baomoi.window2.vn.model.magnitude"
        }
params.update({"dropout": 0.35,
                "layer_num": 1,
                "hidden_size": 40,
                'sequence_lengths': 30,
                'emb_dim': 300,
                })
