# prepare_vectors.py: run this ONCE on your own computer. It is not part of the bot.
# It makes a small word-vector file (vectors.kv) that the bot loads fast.
import numpy as np                                   # numpy does math on lists of numbers
import gensim.downloader as api                      # gensim can download ready-made word vectors
from gensim.models import KeyedVectors               # KeyedVectors = a word -> numbers lookup table

full = api.load("glove-wiki-gigaword-100")           # download GloVe: 400,000 words, 100 numbers each
board_words = open("../../examples/wordlist.txt").read().split()  # the 400 words a board can use

keys = []                                            # the words we will keep
for w in full.index_to_key[:50_000]:                 # the 50,000 most common words come first
    if w.isascii() and w.isalpha():                  # keep only plain a-z words (clues must be a-z)
        keys.append(w)                               # remember this word
for w in board_words:                                # now make sure every board word is included
    if "_" in w:                                     # words like ice_cream have an underscore
        keys.append(w)                               # keep the joined word (its vector is made below)
    elif w in full:                                  # normal board word that GloVe knows
        keys.append(w)                               # keep it even if it is not in the top 50,000
    else:                                            # GloVe does not know this board word
        print("MISSING from GloVe:", w)              # tell us so we can handle it
keys = list(dict.fromkeys(keys))                     # remove duplicates but keep the order

vectors = []                                         # the numbers for each kept word
for w in keys:                                       # go through every kept word
    if "_" in w:                                     # underscore word: average its two halves
        vectors.append(np.mean([full[p] for p in w.split("_")], axis=0))
    else:                                            # normal word: copy its vector
        vectors.append(full[w])

small = KeyedVectors(vector_size=100)                # make an empty lookup table
small.add_vectors(keys, np.array(vectors))           # fill it with our words and numbers
small.save("vectors.kv")                             # (gensim copy, not needed by the bot)
open("words.txt", "w").write("\n".join(keys))        # the bot reads this word list
np.save("vectors.npy", np.array(vectors, dtype=np.float32))  # and these numbers
print("saved", len(keys), "words")                   # show how many words we saved
