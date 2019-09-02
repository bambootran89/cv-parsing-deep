class PassportConfig:
    max_features = 400
    max_seq_l = 20
    egde = 4
    graphcnn_tag_layer = 100
    default_model_path = "weights"
    default_class_path = "weights/classes_sum.json"
    default_vn_embedding_path = 'embedding/baomoi.window2.vn.model.bin'
    default_en_embedding_path = "embedding/GoogleNews-vectors-negative300.bin"
    default_num_feature_path = "weights/num_feature.npy"
    default_unknown_address = 'embedding/unknown_address.npy'
    default_unknown_exp = 'embedding/unknown_exp.npy'
    default_unknown_skill = 'embedding/unknown_skill.npy'
    threshold_confidence_score = 0.0
    mode_debug = False
