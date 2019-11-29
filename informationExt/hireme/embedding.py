#!/usr/bin/env python
__author__ = 'bamboo'
from gensim.models import KeyedVectors
from gensim.parsing.preprocessing import strip_multiple_whitespaces, split_alphanum, strip_tags, remove_stopwords
import string
import numpy as np
from hireme.singleton import Singleton
from nltk.corpus import stopwords
from pymagnitude import Magnitude


class EmbeddingDict(metaclass=Singleton):

    def __init__(self, path, *args, **kwargs):
        self.vectors = Magnitude(path, *args, **kwargs)
        self.vector_size = self.vectors.dim

    def __getitem__(self, word):#[:
        if word in self.vectors:
            return self.vectors.query(word)
        else:
            raise Exception()


class OurKeyedVectors(metaclass=Singleton):
    def __init__(self):
        self.embeddings = {}

    def load(self, emb):
        if str(emb) in self.embeddings:
            return self.embeddings[str(emb)]
        else:
            if '.kv' in emb:
                self.embeddings[str(emb)] = KeyedVectors.load(emb)
            elif '.bin' in emb:
                self.embeddings[str(emb)] = KeyedVectors.load_word2vec_format(emb, binary=True)
            else:
                self.embeddings[str(emb)] = EmbeddingDict(emb)

            return self.embeddings[str(emb)]


class OurWord2Vec():
    def __init__(self, embeddings, maxlen, method='concat', oov=None, tokenizers=None, params=None, set_stop_words = None):
        '''
        Preprocessor class to do cleaning, tokenization, embeddings of a sentence
        :param wv_path: str: path to keyvectors file
        :param maxlen: int: max length of a sentence
        '''
        self.params= params
        if set_stop_words is None:
            self.set_stop_words = set(stopwords.words('english'))
        else:
            self.set_stop_words = set_stop_words

        our_keyvec = OurKeyedVectors()
        np.random.seed(0)
        self.maxlen = maxlen
        self.tokenizers = tokenizers
        self.wvs = []
        self.off_set = 0  # 2^8 languages can be supported
        if tokenizers:
            assert len(embeddings) == len(tokenizers)
        for emb in embeddings:
            if not isinstance(emb, tuple):
                self.wvs.append(our_keyvec.load(emb))
            else:
                self.wvs.append(emb)
        self.method = method
        self.emb_dim = 0
        if self.method=='concat':
            for wv in self.wvs:
                if isinstance(wv, tuple):
                    self.emb_dim += wv[1]
                else:
                    self.emb_dim += wv.vector_size

        elif self.method == 'merged':
            vectors = []
            for wv in self.wvs:
                if isinstance(wv, tuple):
                    if len(vectors) > 0:
                        assert wv[1] == vectors[-1]
                    vectors.append(wv[1])
                else:
                    if len(vectors) > 0:
                        assert wv.vector_size == vectors[-1]
                    vectors.append(wv.vector_size)

            self.emb_dim = vectors[-1] + self.off_set
        else:
            print("method mus be in:", ['concat', 'merged'])
            raise Exception
        self.oov = []
        self.EMAIL = np.random.rand(self.emb_dim, ) * 0.1
        self.DIGIT = np.random.rand(self.emb_dim, ) * 0.1
        self.UNK = np.random.rand(self.emb_dim, )
        self.SOS = np.random.rand(self.emb_dim, ) * 0.01
        self.EOS = np.random.rand(self.emb_dim, ) * 0.01
        self.PAD = np.zeros(self.emb_dim, )
        self.ADDS = []
        if oov:
            for v in oov:
                try:
                    a_set = np.load(v)
                    self.ADDS.append(np.random.rand(self.emb_dim, ))
                    self.oov.append(a_set)
                except:
                    print("%s must be *npy" % v)
                    raise Exception

    def num_to_binary(self, num):
        assert num<256
        a = [int(i) for i in list(bin(num).split('b')[-1])]
        r = [0] * (self.off_set - len(a)) + a
        if len(r)==1:
            return []
        return r

    def preprocess(self, text, funcs=[strip_tags, split_alphanum, remove_stopwords,
                                      strip_multiple_whitespaces]):

        '''
        Clean the raw text
        :param text: str: raw text
        :param funcs: list: list of  cleaning function to use
        :return: str: processed text
        '''
        if self.params is not None:
            return text
        for func in funcs:
            text = func(text)
        text = text.strip().lower()
        return text

    def tokenize(self, text, loc=None):
        '''
        Tokenize the text
        :param text: str
        :return: str: tokenized text
        '''
        tokens_list = []
        loc_tokens_list = []
        if self.tokenizers is not None:
            for tok in self.tokenizers:
                if tok is None:
                    tokens = text.split(" ")
                else:
                    tokens = tok.tokenize(text)
                if type(tokens) is str:
                    tokens = tokens.split(' ')
                stopwords_tokens = self.fix_token(tokens)
                tokens = []
                for w in stopwords_tokens:
                    if w not in self.set_stop_words:
                        tokens.append(w)
                tokens_list.append(list(tokens)[:self.maxlen-2])
                if loc:
                    loc_tokens_list.append(loc[:self.maxlen-1])


        else:
            for _ in range(len(self.wvs)):
                tokens = text.strip(" ")
                stopwords_tokens = self.fix_token(tokens)
                tokens = []
                for w in stopwords_tokens:
                    if w not in self.set_stop_words:
                        tokens.append(w)
                tokens_list.append(tokens[:self.maxlen-2])
                if loc:
                    loc_tokens_list.append(loc[:self.maxlen-1])
        if loc:
            return tokens_list, loc_tokens_list
        else:
            return tokens_list

    def fix_token(self, tokens):
        if self.params is not None:
            return tokens
        fixed_tokens = []
        for tok in tokens:
            if 'mail' in tok or 'thi' in tok or 'thị' in tok:
                fixed_tokens += tok.split("_")
            else:
                fixed_tokens += [tok]
        return fixed_tokens

    def is_email(self, value):
        import re
        pattern = "([a-zA-Z0-9_\-\.]*)@((\[[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.)|(([a-zA-Z0-9\-]+\.)+))([a-zA-Z]{2,4}|[0-9]{1,3})(\]?)"
        if re.search(pattern, value):
            return True
        else:
            return False

    def embed(self, token, at):

        '''
        Embed a token using pretrained word vector
        :param token: str: a token
        :return: numpy array: a vector of shape (emb_dim,)
        '''
        is_unknown = False
        if self.is_email(token):
            if isinstance(self.wvs[at], tuple):
                tok_emb = self.EMAIL[self.wvs[at][1] * at: self.wvs[at][1] * (at + 1)]
            else:
                tok_emb = self.EMAIL[self.wvs[at].vector_size * at: self.wvs[at].vector_size * (at + 1)]
        elif token.isdigit():
            if isinstance(self.wvs[at], tuple):
                tok_emb = self.DIGIT[self.wvs[at][1] * at: self.wvs[at][1] * (at + 1)]
            else:
                tok_emb = self.DIGIT[self.wvs[at].vector_size * at: self.wvs[at].vector_size * (at + 1)]
        else:
            if self.method == 'merged':
                try:
                    if isinstance(self.wvs[at], tuple):
                        tok_emb = np.array(self.wvs[at][0].emb(token))
                    else:
                        tok_emb = self.wvs[at][token]
                    tok_emb = np.concatenate([self.num_to_binary(at), tok_emb])
                except:
                    is_unknown = True
                    vecs = [self.UNK]
                    for i in range(len(self.oov)):
                        if token in self.oov[i]:
                            vecs.append(self.ADDS[i])
                    tok_emb = np.mean(vecs, axis=0)
                if None in tok_emb:
                    # for tuple case
                    is_unknown = True
                    tok_emb = self.UNK[self.wvs[at][1] * at: self.wvs[at][1] * (at + 1)]
            else:
                try:
                    if isinstance(self.wvs[at], tuple):
                        tok_emb = np.array(self.wvs[at][0].emb(token))
                    else:
                        tok_emb = self.wvs[at][token]
                except:
                    # never to be here in case of tuple)
                    is_unknown = True
                    vecs = [self.UNK[self.wvs[at].vector_size * at: self.wvs[at].vector_size * (at + 1)]]
                    for j in range(len(self.oov)):
                        if token in self.oov[j]:
                            vecs.append(self.ADDS[j][self.wvs[at].vector_size * at: self.wvs[at].vector_size * (at + 1)])

                    tok_emb = np.mean(vecs, axis=0)

                if None in tok_emb:
                    # for tuple case
                    is_unknown = True
                    tok_emb = self.UNK[self.wvs[at][1] * at: self.wvs[at][1] * (at + 1)]
        return tok_emb, is_unknown

    def encode(self, text, loc=None, drop_text=0.0):
        '''
        Encode a raw sentence into its embedded representation
        :param text: str: raw text
        :return: numpy array: a tensor of shape (maxlen, emb_dim)
        '''
        text = self.preprocess(text)

        tokens = list(self.tokenize(text, loc=loc))
        loc_tokens_list = None
        if loc is not None:
            tokens_list, loc_tokens_list = tokens
        else:
            tokens_list = tokens

        sum_tok_is_unknow_list = []
        if self.method =='merged':
            save_i = 0
            tok_embs_list = []
            the_best_score = 9999

            for i in range(len(tokens_list)):
                if len(tokens_list[i]) == 0:
                    tokens_list[i] = ["FUCK"]
                    if loc is not None:
                        loc_tokens_list[i] = [-1000]
                tok_embs, tok_is_unknow_list = list(zip(*[self.embed(token, i) for token in tokens_list[i]]))
                sum_tok_is_unknow_list+=tok_is_unknow_list
                tok_embs_list.append(tok_embs)
                if the_best_score > np.sum(tok_is_unknow_list):
                    the_best_score = np.sum(tok_is_unknow_list)
                    save_i = i
            tok_embs = tok_embs_list[save_i]

            pad_length = self.maxlen - 2 - len(tokens_list[save_i])
            tok_embs = [self.SOS] + list(tok_embs) + [self.EOS] + [self.PAD] * pad_length
            tok_embs = np.array(tok_embs)
            return tok_embs, len(tokens_list[save_i]) + 2, (save_i, tokens_list, sum_tok_is_unknow_list, loc_tokens_list)
        else:
            tok_embs_list = []

            for i in range(len(tokens_list)):
                if len(tokens_list[i]) == 0:
                    tokens_list[i] = ["FUCK"]
                    if loc is not None:
                        loc_tokens_list[i] = [-1000]
                tok_embs, tok_is_unknow_list = list(zip(*[self.embed(token, i) for token in tokens_list[i]]))
                sum_tok_is_unknow_list += tok_is_unknow_list
                tok_embs = np.array(tok_embs)
                tok_embs_list.append(tok_embs)
            max_len_token = max([len(i) for i in tokens_list])
            pad_length = self.maxlen - 2 - max_len_token
            tok_embs = np.concatenate(tok_embs_list, axis=1)
            tok_embs = [self.SOS] + list(tok_embs) + [self.EOS] + [self.PAD] * pad_length
            tok_embs = np.array(tok_embs)
            return tok_embs, max_len_token + 2, (None, tokens_list, sum_tok_is_unknow_list, loc_tokens_list)

    def tagger_label_convertor(self, input_slots,seq=[]):  # done
        """
        :param params:
        :param input_slots: input_slots
        :return: return iob tagger
        """
        import numpy as np
        params = self.params
        assert ('sequence_lengths' in params and 'iob_to_id' in params)
        labels = np.ones(params['sequence_lengths']) * params['iob_to_id']["O"]

        for slot in input_slots:
            if 'EOS' in seq[slot["start"]:slot["exclusive_end"]]:
                print("DEBUGING: ",slot['slot'] ,seq[slot["start"]:slot["exclusive_end"]], seq, slot["start"], slot["exclusive_end"])

        for slot in input_slots:
            start = slot['start']
            if start >= params['sequence_lengths']:
                continue
            end = min([slot['exclusive_end'], params['sequence_lengths']])
            s = slot['slot']
            labels[start] = params['iob_to_id']["B-%s" % s]
            for inside in range(start + 1, end, 1):
                labels[inside] = params['iob_to_id']["I-%s" % s]


        r = np.array(labels)
        return r


import unicodedata
class char2Vec():
    def __init__(self, params):
        self.params = params
        self.maxlen = params['sequence_lengths']
        self.number = '0123456789'
        self.alphabet_lower = string.ascii_lowercase
        self.alphabet_upper = (string.ascii_lowercase).upper()
        self.specials = '$@ |.-/'
        self.emb_dim = len(self.number ) + len(self.alphabet_lower) + 1 + len(self.specials)
        np.random.seed(0)
        self.EOS = np.random.rand(self.emb_dim, ) * 0.01
        self.PAD = np.zeros(self.emb_dim, )

    def tokenize(self, text):
        return list(text)

    def encode(self, strng, drop_text=0.1):
        strng = unicodedata.normalize("NFD", strng)
        vectors = []
        seq = self.tokenize(strng)
        for char in seq:
            num_vec = [0 if c != char else 1 for c in self.number]
            alph_vec = [0 if c != char else 1 for c in self.alphabet_lower]
            upper_vec = [1.0 if char in self.alphabet_upper else 0.0]
            spec_vec = [0 if c != char else 1 for c in self.specials]
            vectors.append(upper_vec+num_vec+alph_vec+spec_vec)
        vectors = vectors[:self.maxlen-1] + [self.EOS]
        vectors = vectors + [self.PAD]*(max(0, self.maxlen - len(vectors)))
        return np.array(vectors), seq[:self.maxlen-1]+['#']

    def tagger_label_convertor(self, input_slots):  # done
        """
        :param params:
        :param input_slots: input_slots
        :return: return iob tagger
        """
        import numpy as np
        params = self.params
        assert ('sequence_lengths' in params and 'iob_to_id' in params)
        labels = np.ones(params['sequence_lengths']) * params['iob_to_id']["O"]
        for slot in input_slots:
            start = slot['start']
            if start >= params['sequence_lengths']:
                continue
            end = min([slot['exclusive_end'], params['sequence_lengths']])
            s = slot['slot']
            labels[start] = params['iob_to_id']["B-%s" % s]
            for inside in range(start + 1, end, 1):
                labels[inside] = params['iob_to_id']["I-%s" % s]

        r = np.array(labels)
        return r


if __name__ == "__main__":
    emb = char2Vec({'sequence_lengths':300})
    print(emb.encode("Tran Huu Cuong"))