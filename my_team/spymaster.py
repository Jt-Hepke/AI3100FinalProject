# spymaster.py: reads the board, gives one clue and a number.
# Big idea: our operative follows a fixed rule (brain.py). So we TEST every clue word against
# that rule and pick the clue that gets our words with no mistakes. Every target word must also
# really relate to the clue by meaning, according to ALL of our word models (not just one).
import json                                          # to read and write JSON
import sys                                           # to read stdin and write stdout
import time                                          # to keep track of how long we have used
import numpy as np                                   # numpy does the math
import brain                                         # code shared with the operative

TOP_K = 12                                           # how many first-move clues we look ahead on
TIME_LIMIT = 4.0                                     # stop looking ahead after this many seconds
LOOK_VOCAB = 8000                                    # during look-ahead we only try the 8,000 most common clue words (faster)


def table(kv, rows, mine, level, vocab=None):
    # For every clue word, work out how many of our words come first, in a row, and are truly related.
    # rows = row numbers of the board words in kv; mine = True where that board word is ours.
    d, m = kv.blocks                                 # numbers per model, number of models
    board = kv.vecs[rows]                            # the board words' vectors
    vecs = kv.vecs if vocab is None else kv.vecs[:vocab]  # which clue words to try
    sims = vecs @ board.T                            # average match of every clue word to every board word
    low = None                                       # the weakest single-model match (filled below)
    for j in range(m):                               # look at each word model on its own
        part = (vecs[:, j * d:(j + 1) * d] @ board[:, j * d:(j + 1) * d].T) * m  # that model's cosine
        low = part if low is None else np.minimum(low, part)  # keep the smallest
    order = np.argsort(-sims, axis=1, kind="stable") # for each clue word: board words, best first
    ranked = np.take_along_axis(sims, order, axis=1)  # the sorted match numbers
    ranked_low = np.take_along_axis(low, order, axis=1)  # the weakest-model numbers, same order
    good = mine[order] & (ranked >= level[0]) & (ranked_low >= level[1])  # ours AND truly related
    run = np.cumprod(good, axis=1).sum(axis=1)       # how many in a row from the top
    n = len(rows)                                    # number of face-down words
    idx = np.arange(len(vecs))                       # one number per clue word
    nxt = np.minimum(run, n - 1)                     # position of the first word we do NOT guess
    gap = ranked[idx, np.maximum(run - 1, 0)] - ranked[idx, nxt]  # how clearly the guesses beat the next word
    gap = np.where(run >= n, 9.0, gap)               # nothing left to confuse: perfect
    run = np.where(gap < brain.GAP, run - brain.GAP_CUT, run)  # optional safety cut (0 = off)
    run = np.clip(run, 0, 9)                         # the rules allow 1 to 9
    return run, gap, order                           # results for every clue word


def legal(cand, live_words):
    if not (cand.isascii() and cand.isalpha() and 1 <= len(cand) <= 30):  # plain a-z only
        return False                                 # reject anything else
    return not any(w in cand or cand in w for w in live_words)  # no overlap with ANY face-down word


def solo_turns(kv, rows, mine, level, limit=12):
    # Estimate how many turns we still need to finish, if we keep giving the best clue each turn.
    rows, mine = list(rows), list(mine)              # work on copies
    turns = 0                                        # turns used so far
    while any(mine) and turns < limit:               # until all of our words are found
        run, gap, order = table(kv, rows, np.array(mine), level, LOOK_VOCAB)  # best clues right now
        best = int(np.lexsort((-gap, -run))[0])      # the best clue word
        k = max(int(run[best]), 1)                   # words it gets (at least 1)
        guessed = order[best][:k]                    # which board positions get guessed
        keep = [i for i in range(len(rows)) if i not in set(guessed.tolist()) or not mine[i]]  # drop our guessed words
        rows = [rows[i] for i in keep]               # shrink the board
        mine = [mine[i] for i in keep]               # and the "ours" list
        turns += 1                                   # that took one turn
    return turns                                     # estimate


def candidates(kv, request, level, limit):
    live = [c for c in request["board"] if not c["revealed"]]  # every face-down card (we never ignore any)
    words = [c["word"] for c in live]                # their words
    mine = np.array([c["type"] == request["team"] for c in live])  # True for our cards
    rows = [kv.row[w] for w in words]                # their rows in kv (all 400 board words are in kv)
    run, gap, order = table(kv, rows, mine, level)   # score every clue word
    out = []                                         # good clues, best first
    for i in np.lexsort((-gap, -run)):               # most words first, then the clearest gap
        if run[i] < 1 or len(out) >= limit:          # nothing good left, or enough clues
            break                                    # stop
        cand = kv.words[i]                           # the clue word
        if not legal(cand, words):                   # illegal clue?
            continue                                 # skip it
        for k in range(int(run[i]), 0, -1):          # try the full count, then fewer
            sims_row = [kv.similarity(cand, w) for w in words]  # our operative's exact scores
            if all(mine[words.index(g)] for g in brain.choose_guesses(sims_row, words, k)):  # all ours?
                out.append((cand, k, float(gap[i]), order[i][:k].tolist(), level))  # keep it
                break                                # done with this clue word
    return out, rows, mine, words                    # also return the board info


def give_clue(request, kv):
    t0 = time.time()                                 # start the clock
    pool, seen = [], set()                           # good clues from every strictness level
    for level in brain.LEVELS[:-1]:                  # the two stricter meaning levels, strictest first
        cands, rows, mine, words = candidates(kv, request, level, TOP_K)  # clues at this level
        for c in cands:                              # each clue
            if c[0] not in seen:                     # keep the first (strictest) time we see it
                seen.add(c[0]); pool.append(c)       # add to the pool
        if pool and not brain.ALL_LEVELS:            # old behaviour: stop at first level that works
            break                                    # stop
    if not pool:                                     # nothing yet: allow the loosest level as a last resort
        cands, rows, mine, words = candidates(kv, request, brain.LEVELS[-1], TOP_K)  # loosest level
        pool = cands                                 # use those clues
    if not pool:                                     # still nothing
        return fallback(kv, request)                 # safe legal clue
    best, best_turns = pool[0], 99                   # default to the first clue
    for cand, k, gap, targets, level in pool:        # look ahead on each good clue
        if time.time() - t0 > TIME_LIMIT:            # running out of time?
            break                                    # stop looking ahead
        keep = [i for i in range(len(rows)) if i not in set(targets)]  # board after those words are found
        turns = 1 + solo_turns(kv, [rows[i] for i in keep], [mine[i] for i in keep], level)  # total turns
        if turns < best_turns or (turns == best_turns and k > best[1]):  # fewer turns wins; then more words
            best, best_turns = (cand, k, gap, targets, level), turns  # remember it
    return best[0], best[1]                          # the clue and its count


def fallback(kv, request):
    live = [c for c in request["board"] if not c["revealed"]]  # every face-down card
    words = [c["word"] for c in live]                # their words
    mine = [c["word"] for c in live if c["type"] == request["team"]]  # our words
    target = kv.row[mine[0]] if mine and mine[0] in kv else 0  # aim at one of our words
    for i in np.argsort(-(kv.vecs @ kv.vecs[target])):  # clue words closest to our target first
        cand = kv.words[int(i)]                      # the clue word
        if legal(cand, words):                       # same legality check as always
            return cand, 1                           # a one-word clue
    return "alpha", 1                                # should never happen


def main():
    request = json.load(sys.stdin)                   # read the request from the engine
    try:
        kv = brain.load()                            # load the vectors once
        clue, count = give_clue(request, kv)         # decide the clue
    except Exception as e:                           # anything unexpected
        print("ERROR", repr(e), file=sys.stderr)     # log it for us
        clue, count = fallback(kv, request)          # still give a legal clue
    print(f"clue={clue} count={count}", file=sys.stderr)  # debug text goes to stderr
    json.dump({"clue": clue, "count": count}, sys.stdout)  # the answer goes to stdout


if __name__ == "__main__":
    main()
