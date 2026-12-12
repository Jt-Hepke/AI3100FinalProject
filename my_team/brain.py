# brain.py: code shared by BOTH bots (spymaster and operative).
# Sharing code is allowed. It lets the spymaster know exactly how our operative will guess.
import numpy as np                                   # numpy does the math
from wordvecs import Vectors                         # our word-vector helper

MIN_SIM = 0.20                                       # operative never guesses a word weaker than this (after the first guess)
REL_ENS = 0.30                                       # a target must match the clue this well on average over all word models
REL_MIN = 0.10                                       # ...and every single word model must agree at least this much
GAP = 0.02                                           # safety gap between the last guessed word and the next one
LEVELS = [(0.25, 0.05), (0.22, 0.02), (0.20, 0.00)]  # (REL_ENS, REL_MIN) pairs, strictest first; relax only if nothing works


def load():
    return Vectors.load()                            # load the word vectors (one copy per process)


def choose_guesses(sims, options, count):
    # sims[i] = how well option i matches the clue. Returns the words our operative will guess.
    # (We never use the bonus guess: our spymaster already counts every word it wants guessed.)
    order = np.argsort(-np.asarray(sims), kind="stable")  # best match first (ties keep board order)
    guesses = [options[order[0]]]                    # we must guess at least once
    for i in order[1:count]:                         # then up to count words in total
        if sims[i] < MIN_SIM:                        # this word looks too weak
            break                                    # stop guessing
        guesses.append(options[i])                   # add the word
    return guesses                                   # best first

GAP_CUT = 0                                          # 1 = old behaviour (give one fewer when the gap is small)
ALL_LEVELS = True                                    # True = pool clues from every strictness level
