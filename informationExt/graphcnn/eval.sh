export PYTHONPATH=./

python graphcnn/key_value_model.py --do_test=True --init_checkpoint=graphcnn/data/output --val_dataset=graphcnn/data/dataset_test_sum.json
