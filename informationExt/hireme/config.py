__author__ = 'bamboo'


class EnConfig:
    max_features = 400
    max_seq_l = 25
    egde = 4
    graphcnn_tag_layer = 70
    name_cache = 'en_cache/'
    default_model_path = "en_weights"
    default_class_path = "en_weights/en_classes_sum.json"
    default_en_embedding_path = "embedding/GoogleNews-vectors-negative300.bin"
    default_num_feature_path = "en_weights/num_feature.npy"
    threshold_confidence_score = 0.0
    mode_debug = False
    max_visual_size = 7


class VnConfig:
    max_features = 400
    max_seq_l = 25
    egde = 4
    graphcnn_tag_layer = 70
    name_cache = 'vn_cache/'
    default_model_path = "vn_weights"
    default_class_path = "vn_weights/vn_classes_sum.json"
    default_vn_embedding_path = 'embedding/baomoi.window2.vn.model.bin'
    default_num_feature_path = "vn_weights/num_feature.npy"
    threshold_confidence_score = 0.0
    mode_debug = False
    max_visual_size = 7
