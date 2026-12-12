# operative.py: reads the clue and picks which face-down words to guess.
import json                                          # to read and write JSON
import sys                                           # to read stdin and write stdout
import brain                                         # code shared with the spymaster


def guess(request, kv):
    clue = request["clue"]["word"].lower()           # the clue word
    count = request["clue"]["count"]                 # how many words it points to
    options = [c["word"] for c in request["board"] if not c["revealed"]]  # face-down words
    if clue not in kv:                               # we do not know this clue word
        return options[:1]                           # still must guess once
    sims = [kv.similarity(clue, w) if w in kv else -2.0 for w in options]  # match score for each word
    return brain.choose_guesses(sims, options, count)  # same rule the spymaster uses to predict us


def main():
    request = json.load(sys.stdin)                   # read the request from the engine
    json.dump({"guesses": guess(request, brain.load())}, sys.stdout)  # print the answer as JSON


if __name__ == "__main__":
    main()
