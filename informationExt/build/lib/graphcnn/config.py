class PassportConfig:

    max_features = 600
    egde = 4
    graphcnn_key_layer2 = 300
    graphcnn_value_layer2 = 300
    default_model_path = "weights"
    default_class_path = "weights/classes_sum.json"
    default_tfidf_path = "weights/tfidf_tokenizer.joblib"
    default_num_feature_path = "weights/num_feature.npy"
    threshold_confidence_score = 0.7
    mode_debug = False