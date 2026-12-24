"""Read with a Turkish language model (CTC beam search).

Plain reading takes the most likely character at every step. That often gives words that are almost
right ("Bhikkat" for "dikkat"). Like other handwriting readers (PyLaia, Transkribus), we use a language model:

1. Keep the best 24 readings at the same time, not only one.
2. A character language model says how Turkish each reading looks: after "ğ" an "ı" is likely,
   a "q" is not. It learned this from Turkish text.
3. When a word ends, look it up in our word list and in the Turkish word analyzer (Zeyrek). Real words
   get a bonus.

The network is not changed. Only the way we turn its guesses into text is smarter.
"""

# imports: math tools, text tools, numbers, the neural network library and our own helper files
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from correct import is_turkish_word
from own_reader import CHARS, INDEX, batch_tensors, prepare, to_tensor

# the folder where this file lives, used to find the data and model folders
HERE = Path(__file__).resolve().parent


# a model that has learned which Turkish letters usually follow which other letters
class CharLM:
    """Character n-gram language model: long contexts are mixed with shorter ones (Witten-Bell smoothing)."""

    # sets up empty letter counts
    def __init__(self, n=6):
        self.n = n
        self.counts = [defaultdict(lambda: defaultdict(int)) for _ in range(n)]
        self.vocab = set(CHARS)

    # learns from Turkish texts by counting which letter comes after which letters
    def train(self, texts):
        # go through every text line
        for text in texts:
            line = "^" * (self.n - 1) + text
            for i in range(self.n - 1, len(line)):
                ch = line[i]
                # count what follows the last 0, 1, 2 ... letters
                for k in range(self.n):  # context of length k
                    self.counts[k][line[i - k: i]][ch] += 1
        # clear the saved answers because the counts changed
        self._cache = {}
        return self

    # gives a score for how likely a letter is after the given earlier letters
    def logp(self, context, ch):
        # look up a saved answer first so repeated questions are fast
        context = ("^" * (self.n - 1) + context)[-(self.n - 1):]
        key = (context, ch)
        if key in self._cache:
            return self._cache[key]
        # start with a tiny equal chance for every letter, then improve it using longer and longer contexts
        p = 1.0 / (len(self.vocab) + 1)  # uniform at the bottom
        for k in range(0, self.n):
            table = self.counts[k].get(context[len(context) - k:] if k else "")
            if not table:
                continue
            total = sum(table.values())
            types = len(table)
            lam = total / (total + types)
            p = lam * table.get(ch, 0) / total + (1 - lam) * p
        # turn the chance into a score and save it for next time
        value = math.log(p)
        self._cache[key] = value
        return value


# collects all the Turkish text the language model learns from (without the test pages)
def turkish_texts(exclude_pages=(15, 18, 19, 20, 21)):
    """Turkish text to learn from: our letter corpus, Atatürk's letter and the downloaded texts (Nutuk, speeches,
    history books, Wikipedia), without the test and check pages."""
    # start with the letter corpus we made
    texts = []
    corpus = HERE / "data" / "corpus" / "letters_tr.txt"
    if corpus.exists():
        texts += [l.strip() for l in corpus.read_text(encoding="utf-8").splitlines() if l.strip()]
    # add Atatürk's letter pages, except the test and check pages
    wiki = HERE / "data" / "ataturk" / "wikitext"
    for f in sorted(wiki.glob("letter-1931-p*.txt")):
        if int(f.stem[-2:]) in exclude_pages:
            continue
        t = re.sub(r"<noinclude>.*?</noinclude>", " ", f.read_text(encoding="utf-8"), flags=re.S)
        t = re.sub(r"<[^>]+>|\{\{[^}]*\}\}|''", " ", t)
        texts += [l.strip() for l in t.splitlines() if l.strip()]
    # add extra downloaded text, skipping lines that overlap with test pages
    extra = HERE / "data" / "lm_text"
    if extra.exists():
        held_out = held_out_word_runs(exclude_pages)
        for f in sorted(extra.glob("*.txt")):
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not word_runs(line) & held_out:  # no shared 5-word run with a test or check page
                    texts.append(line)
    # keep only the characters our model knows
    return ["".join(c for c in t if c in INDEX) for t in texts]


# cuts a text into words and returns every group of 5 words in a row
def word_runs(text, n=5):
    # split into words and build the groups of 5
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i: i + n]) for i in range(len(words) - n + 1)}


# collects the 5-word groups of all test and check pages, so we can keep them out of training
def held_out_word_runs(pages):
    """All 5-word runs of the test and check pages of Atatürk's letter. Downloaded text that shares
    one of them is left out of the language model, so the test stays fair."""
    # word groups from the Atatürk test and check pages
    runs = set()
    for page in pages:
        f = HERE / "data" / "ataturk" / "wikitext" / f"letter-1931-p{page:02d}.txt"
        if f.exists():
            t = re.sub(r"<noinclude>.*?</noinclude>|<[^>]+>|\{\{[^}]*\}\}|''", " ", f.read_text(encoding="utf-8"), flags=re.S)
            runs |= word_runs(t)
    # Also the other writers' test lines and the check pages from the team's photos, so that the
    # language model never sees a sentence it is later measured on.
    # word groups from the other writers' test lines
    other = HERE / "data" / "real_lines" / "checked.json"
    if other.exists():
        import json
        for e in json.loads(other.read_text(encoding="utf-8")):
            runs |= word_runs(e["text"])
    # word groups from the team's own photo pages
    user = HERE / "data" / "hand" / "user_texts.py"
    if user.exists():
        import runpy
        lines = runpy.run_path(str(user))["LINES"]
        for page in ("u78n", "u80n", "u81n", "u84n", "u86n"):
            runs |= word_runs(" ".join(lines.get(page, {}).values()))
    # word groups from the sample page below
    runs |= word_runs(SAMPLE_PAGE_TEXT)
    return runs


# The text of one more photo we try the whole reader on (data/hand/user_pages/u88.png), kept out too.
SAMPLE_PAGE_TEXT = ("Bazı canlılar tarafından kimyasal enerjinin ışık enerjisine dönüştürülmesidir. Işığın üretileceği "
                    "hücrede lusiferin (renk pigmenti) maddesi oksijenle reaksiyona girer. Bunun sonucunda ışık açığa "
                    "çıkar. (reaksiyon lusiferaz enzimi tarafından ATP kullanarak gerçekleştirilir. Ateşböceği, bazı "
                    "larvalar ve pekçok deniz canlısında görülür.")


# file with a list of known Turkish words made from our language model text
WORDS_FILE = HERE / "models" / "turkish_words.txt"  # word list from the language model text (Wikipedia, Nutuk ...)
_WORDS = None


# returns the set of known Turkish words (loads the file only the first time)
def known_words():
    """Words seen at least twice in the Turkish text we learn from. They also cover terms and names the analyzer does not know."""
    global _WORDS
    # load the word list from the file the first time only
    if _WORDS is None:
        _WORDS = set(WORDS_FILE.read_text(encoding="utf-8").split()) if WORDS_FILE.exists() else set()
    return _WORDS


# makes the word list file from the texts and says how many words it has
def build_word_list(texts, min_count=2):
    # counts how often each word appears
    from collections import Counter
    counts = Counter(w.lower() for t in texts for w in re.findall(r"\w+", t))
    # keep words that appear often enough and save them to the file
    words = sorted(w for w, c in counts.items() if c >= min_count and len(w) >= 2 and not w.isdigit())
    WORDS_FILE.write_text("\n".join(words), encoding="utf-8")
    return len(words)


# says if a word is real Turkish (checks our word list and the Turkish word analyzer)
@lru_cache(maxsize=200_000)
# remove punctuation around the word, then check it
def real_word(word):
    w = word.strip(".,;:!?'\"()-")
    return len(w) >= 2 and (w.lower() in known_words() or is_turkish_word(w.lower()))


# reads one text line from the network's guesses, keeping many possible readings at once
def beam_decode(logprobs, lm, beam=24, alpha=0.5, beta=1.0, gamma=1.0, top_k=8):
    """CTC prefix beam search. logprobs: (time, classes) log-softmax of one line.
    alpha: weight of the language model, beta: bonus per character, gamma: bonus per real word."""
    # how many time steps the network gave for this line
    T = logprobs.shape[0]
    # each beam: prefix -> (log p ending in blank, log p ending in non-blank)
    # the list of best readings so far, starting with an empty text
    beams = {"": (0.0, -math.inf)}
    lm_score = {"": 0.0}

    # adds two chances together without losing precision
    def logsumexp(a, b):
        if a == -math.inf:
            return b
        if b == -math.inf:
            return a
        m = max(a, b)
        return m + math.log(math.exp(a - m) + math.exp(b - m))

    # gives a reading its total score: network score, language score and a length bonus
    def total(prefix, pb_pnb):
        return logsumexp(*pb_pnb) + alpha * lm_score[prefix] + beta * len(prefix)

    # go through the line step by step and extend every reading with the likely next letters
    for t in range(T):
        row = logprobs[t]
        candidates = np.argsort(row)[-top_k:]
        new = defaultdict(lambda: [-math.inf, -math.inf])
        # try every reading with every likely next character
        for prefix, (pb, pnb) in beams.items():
            p_all = logsumexp(pb, pnb)
            for c in candidates:
                lp = float(row[c])
                # a blank means no new letter, so the reading stays the same
                if c == 0:  # blank
                    nb = new[prefix]
                    nb[0] = logsumexp(nb[0], p_all + lp)
                    continue
                # a real letter: make the longer reading and score it with the language model
                ch = CHARS[c - 1]
                last = prefix[-1] if prefix else None
                ext = prefix + ch
                if ext not in lm_score:
                    s = lm_score[prefix] + lm.logp(prefix, ch)
                    if ch == " " and prefix:  # a word ended: bonus if it is real Turkish
                        word = prefix.split(" ")[-1]
                        s += gamma * (1.0 if real_word(word) else 0.0) / max(alpha, 1e-6)
                    lm_score[ext] = s
                nb = new[ext]
                # a repeated letter only counts as new if a blank came between
                if ch == last:
                    nb[1] = logsumexp(nb[1], pb + lp)  # repeated char needs a blank between
                    same = new[prefix]
                    same[1] = logsumexp(same[1], pnb + lp)
                else:
                    nb[1] = logsumexp(nb[1], p_all + lp)
        # keep only the best readings and drop the rest
        beams = dict(sorted(new.items(), key=lambda kv: total(kv[0], kv[1]), reverse=True)[:beam])

    # gives a last bonus to a reading whose final word is real Turkish
    def final(prefix, v):
        s = total(prefix, v)
        word = prefix.split(" ")[-1] if prefix else ""
        if word and real_word(word):
            s += gamma
        return s

    # pick the best reading and return it as text
    return max(beams.items(), key=lambda kv: final(kv[0], kv[1]))[0].strip()


# reads many line pictures with the model and the Turkish language model
@torch.no_grad()
def read_lines_lm(model, grays, lm, **kw):
    """Like own_reader.read_lines, but with the language model."""
    out = []
    # take 16 lines at a time
    for start in range(0, len(grays), 16):
        # turn each line picture into numbers the model can read
        chunk = [to_tensor(prepare(g)) for g in grays[start: start + 16]]
        batch, widths = batch_tensors(chunk)
        # the model gives chances for every letter, then each line is decoded into text
        logp = model(batch).log_softmax(-1).numpy()
        for lp, n in zip(logp, model.out_lengths(widths)):
            out.append(beam_decode(lp[: int(n)], lm, **kw))
    return out


# reads many line pictures with several models together plus the Turkish language model
@torch.no_grad()
def read_lines_ensemble_lm(models, grays, lm, alpha=0.6, beta=1.0, gamma=0.5, beam=24):  # tuned on the check page
    """Ensemble: several networks look at the same line; we average their character chances,
    then read with the language model. All networks have the same shape, so their steps line up."""
    out = []
    # take 16 lines at a time
    for start in range(0, len(grays), 16):
        # turn each line picture into numbers the model can read
        chunk = [to_tensor(prepare(g)) for g in grays[start: start + 16]]
        batch, widths = batch_tensors(chunk)
        # average the chances from all the models
        probs = sum(m(batch).softmax(-1) for m in models) / len(models)
        logp = probs.clamp_min(1e-12).log().numpy()
        # decode each line into text with the language model
        for lp, n in zip(logp, models[0].out_lengths(widths)):
            out.append(beam_decode(lp[: int(n)], lm, beam=beam, alpha=alpha, beta=beta, gamma=gamma))
    return out
