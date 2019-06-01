from sklearn.feature_extraction.text import TfidfVectorizer
from graphcnn.config import PassportConfig
from pyvi import ViTokenizer
import re

class Tokenizer():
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
