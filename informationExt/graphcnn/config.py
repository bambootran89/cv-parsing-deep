class PassportConfig:

    max_features = 600
    egde = 4
    graphcnn_key_layer = 400
    graphcnn_value_layer = 400
    default_model_path = "weights"
    default_class_path = "weights/classes_sum.json"
    default_tfidf_path = "weights/tfidf_tokenizer.joblib"
    default_embedding_path = default_tfidf_path #"weights/pretrained_word2vec.bin"
    default_num_feature_path = "weights/num_feature.npy"
    default_vocab_path = "weights/vocabs.npy"
    default_the_best_model = "weights/the_best_model/saved_model.pb"
    threshold_confidence_score = 0.60
    mode_debug = False