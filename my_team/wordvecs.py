# wordvecs.py: a tiny word-vector helper that needs only numpy (no gensim).
import os                                            # to build file paths
import numpy as np                                   # numpy does the math


class Vectors:                                       # lookup table: word -> list of numbers
    def __init__(self, words, vecs):
        self.words = words                           # list of words, one per row
        self.row = {w: i for i, w in enumerate(words)}  # word -> row number
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)  # length of every vector
        self.vecs = vecs / np.maximum(norms, 1e-9)   # make every vector length 1 (so dot = cosine)

    blocks = (1, 1)                                  # (numbers per model, number of models)

    @staticmethod
    def load():
        here = os.path.dirname(os.path.abspath(__file__))  # the folder this file is in
        words = open(os.path.join(here, "words.txt")).read().split()  # the word list
        vecs = np.load(os.path.join(here, "vectors.npy")).astype(np.float32)  # the numbers
        d, m = map(int, open(os.path.join(here, "blocks.txt")).read().split())  # numbers per model, models
        for j in range(m):                           # make each model's part length 1
            part = vecs[:, j * d:(j + 1) * d]        # this model's numbers
            part /= np.maximum(np.linalg.norm(part, axis=1, keepdims=True), 1e-9)  # normalize in place
        kv = Vectors(words, vecs / np.sqrt(m))       # whole vector has length 1, so dot = AVERAGE cosine of the models
        kv.blocks = (d, m)                           # remember the layout
        return kv                                    # the table

    def __contains__(self, w):
        return w in self.row                         # do we know this word?

    def similarity(self, a, b):
        return float(self.vecs[self.row[a]] @ self.vecs[self.row[b]])  # cosine of two words

    def most_similar(self, positive, topn=20):
        target = self.vecs[[self.row[w] for w in positive]].mean(axis=0)  # average of the group
        scores = self.vecs @ target                  # cosine-like score against every word
        out = []                                     # the results
        for i in np.argsort(-scores)[: topn + len(positive)]:  # best first
            w = self.words[i]                        # the word at this row
            if w not in positive:                    # skip the group's own words
                out.append((w, float(scores[i])))    # keep (word, score)
            if len(out) == topn:                     # enough results
                break                                # stop
        return out
