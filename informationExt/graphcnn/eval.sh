export PYTHONPATH=./

python graphcnn/key_value_model.py --do_eval=True --init_checkpoint=data/output --val_dataset=data/dataset_test_sum.json
