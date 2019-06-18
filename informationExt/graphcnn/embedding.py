from sklearn.feature_extraction.text import TfidfVectorizer
from graphcnn.config import PassportConfig
from pyvi import ViTokenizer
import re
from gensim.models import Word2Vec
import numpy as np


class Tfidfmodel():
    def __init__(self, config=PassportConfig()):
        self.vectorizer = TfidfVectorizer(ngram_range=(1,5), max_features=config.max_features)

    def fit_on_texts(self, sentences):
        sentences = [self.tokenize(s) for s in sentences]
        self.vectorizer.fit(sentences)

    def vec_to_text(self,vecs):
        return self.vectorizer.inverse_transform(vecs)

    def texts_to_sequences(self, sentences):
        sentences = [self.tokenize(s) for s in sentences]

        return self.vectorizer.transform(sentences).toarray()

    def tokenize(self, text):
        # type: (str) -> (List[Token], List[str])
        # token_str = ViTokenizer.tokenize(text.lower())
        text = re.sub("\uf0b7|\uf091|\uf007|\uf095|\uf0f6|\uf005|\uf0fc", "", text)
        token_str = ViTokenizer.tokenize(text)
        return token_str


class Word2VecModel():

    def __init__(self, path=None, config=PassportConfig()):
        self.max_features = config.max_features
        if path is None:
            import os
            current_file_path = os.path.realpath(__file__)
            current_dir = os.path.dirname(current_file_path)
            path = os.path.join(current_dir, config.default_embedding_path)
            print(path)

        self.model = Word2Vec.load(path)

    def texts_to_sequences(self, sentences):
        sentences = [self.tokenize(s) for s in sentences]
        array = []
        for sent in sentences:
            vecs = []
            for word in sent.split(" "):
                try:
                    vecs.append(self.model.wv[word])
                except:
                    print(word)
            if len(vecs) == 0:
                array.append(np.zeros(self.max_features))
            else:
                array.append(np.mean(np.array(vecs), axis=0))
        return np.array(array)

    def tokenize(self, text):
        # type: (str) -> (List[Token], List[str])
        # token_str = ViTokenizer.tokenize(text.lower())
        text = re.sub("\uf0b7|\uf091|\uf007|\uf095|\uf0f6|\uf005|\uf0fc", "", text)
        token_str = ViTokenizer.tokenize(text)
        return token_str
