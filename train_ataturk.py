"""Teach our network real Turkish handwriting with Atatürk's 1931 letter.

The letter (21 handwritten pages) is public domain; its text comes from Turkish Wikisource.
We go on from an earlier network (--start) and train it on the checked line pictures of the letter
(data/ataturk/checked_texts.py) and, if they are there, on other people's lines (data/hand).

Pages 15, 19, 20 and 21 are kept for the test. Page 18 and five notebook pages from other writers are kept for
choosing the best network. None of them is used for training.
We also read the checked lines of the TurkishOCR-Bench notes (other writers). That data set is
only for testing (it must not be used for training), so we only measure on it.

Usage (from the project folder; the training pictures in data/ are not in the repository):
    python train_ataturk.py --steps 1500
"""

# brings in tools to open photos, train the reader and check its scores
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from own_reader import INDEX, load_model
from train_real import score, train

# finds the folder with pictures of lines from the letter
HERE = Path(__file__).resolve().parent
LINES = HERE / "data" / "ataturk" / "lines"
# saves four pages for testing and page 18 for choosing the best reader
TEST_PAGES = {15, 19, 20, 21}
CHECK_PAGES = {18}
# Check pages from other writers too, so training keeps the network that reads everyone best, not
# only Atatürk. Whole pages are held out (never trained on): notebook notes from four other writers.
CHECK_USER_PAGES = {"u78n", "u80n", "u81n", "u84n", "u86n"}  # pages no network had seen when we chose them


# pairs each picture of handwriting with its checked text
def ataturk_lines():
    # finds the checked words for the letter and the extra pages
    sys.path.insert(0, str(HERE / "data" / "ataturk"))
    from checked_texts import EXTRA, LINES as CHECKED

    # goes through the letter one page and one line at a time
    items = []
    for page, lines in CHECKED.items():
        for number, text in lines.items():
            # opens each line in shades of gray and keeps only symbols the reader knows
            gray = np.asarray(Image.open(LINES / f"letter-1931-p{page:02d}-{number:02d}.png").convert("L"))
            items.append({"page": page, "gray": gray, "text": "".join(c for c in text if c in INDEX)})
    # gets more handwriting samples and leaves out signs
    import runpy  # Turkish written by hand: notebook, signs, labels (data/hand)
    # other people's handwriting is private and not shared; without it we train on Atatürk's lines only
    hand_file = HERE / "data" / "hand" / "checked_texts.py"
    hand = runpy.run_path(str(hand_file)) if hand_file.exists() else {"LINES": {}}
    HAND, SIGNS = hand["LINES"], {}  # signs and placards are not used for training
    # looks for the text of lines cut from full pages
    hand_dir = HERE / "data" / "hand" / "lines"
    pages_file = HERE / "data" / "hand" / "page_texts.json"  # pen-on-paper pages cut by cut_pages.py
    PAGE_LINES = json.loads(pages_file.read_text(encoding="utf-8")) if pages_file.exists() else {}
    # gets the words from photos the team collected
    user_file = HERE / "data" / "hand" / "user_texts.py"
    user = runpy.run_path(str(user_file))["LINES"] if user_file.exists() else {}  # photos the team collected
    more_file = HERE / "data" / "hand" / "more_texts.py"  # more lines, kept only if close to what our network read
    # adds these lines to the matching pages
    if more_file.exists():
        for p, d in runpy.run_path(str(more_file))["LINES"].items():
            user.setdefault(p, {}).update(d)
    # matches each line to its picture by page name and line number
    USER_LINES = {f"../user_lines/{p}-{k:02d}": t for p, d in user.items() for k, t in d.items()}
    # opens each picture in shades of gray
    for name, text in {**HAND, **SIGNS, **PAGE_LINES, **USER_LINES}.items():
        gray = np.asarray(Image.open(hand_dir / f"{name}.png").convert("L"))
        # marks selected pages for checking so the reader never trains on them
        held_out = name.startswith("../user_lines/") and name.split("/")[-1].rsplit("-", 1)[0] in CHECK_USER_PAGES
        items.append({"page": -1 if held_out else 0, "gray": gray, "text": "".join(c for c in text if c in INDEX)})
    # adds pictures and words from extra pages for training
    for name, lines in EXTRA.items():  # more pages, always for training (page number 0)
        for number, text in lines.items():
            gray = np.asarray(Image.open(LINES / f"{name}-{number:02d}.png").convert("L"))
            items.append({"page": 0, "gray": gray, "text": "".join(c for c in text if c in INDEX)})
    # removes possible copies of test lines
    return drop_test_lookalikes(items)


# leaves out extra training lines that look too much like test text
def drop_test_lookalikes(items):
    """Never train on a line that matches a test line (pictures found online can be the same page as a test page)."""
    # reads the test lines in small letters so capitals make no difference
    import difflib
    if not (HERE / "data/real_lines/checked.json").exists():
        return items  # the test lines of other writers are not here, so there is nothing to compare with
    tests = [e["text"].lower() for e in json.loads((HERE / "data/real_lines/checked.json").read_text(encoding="utf-8"))]
    # prepares each line for the same check
    keep = []
    for e in items:
        t = e["text"].lower()
        # checks extra lines over eight characters long for more than an 80% match
        same = e["page"] == 0 and len(t) > 8 and any(
            difflib.SequenceMatcher(None, t, x).quick_ratio() > 0.8 and difflib.SequenceMatcher(None, t, x).ratio() > 0.8
            for x in tests)
        # keeps the line if it passes this check
        if not same:
            keep.append(e)
    return keep


# collects notes from other writers to test the reader
def other_writers():
    """The checked lines of the handwritten notes: used only to measure."""
    # finds the checked text for each note
    folder = HERE / "data" / "real_lines"
    if not (folder / "checked.json").exists():
        return []
    items = json.loads((folder / "checked.json").read_text(encoding="utf-8"))
    # pairs each gray picture with the letters and symbols the reader knows
    for e in items:
        e["gray"] = np.asarray(Image.open(folder / e["file"]).convert("L"))
        e["text"] = "".join(c for c in e["text"] if c in INDEX)
    return items


# trains the reader and compares its scores before and after training
def main():
    # sets how long to train and where to load and save the reader
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--out", default="models/ataturk_training.pt")
    parser.add_argument("--start", default="models/ataturk_v20.pt", help="network to go on from")
    # sets how fast the reader learns, which chip it uses and how many lines it sees at once
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cpu", help="cuda = train on the graphics card (much faster)")
    parser.add_argument("--batch", type=int, default=16, help="lines per training step")
    # sets how to vary the training and how often to show the letter
    parser.add_argument("--seed", type=int, default=1, help="a different seed gives a different network (for the ensemble)")
    parser.add_argument("--ataturk-weight", type=int, default=1, help="show Atatürk letter lines this many times more often")
    args = parser.parse_args()

    # keeps all check and test pages out of training
    items = ataturk_lines()
    train_items = [e for e in items if e["page"] not in TEST_PAGES | CHECK_PAGES | {-1}]
    # repeats lines from the 1931 letter as often as requested
    ata = [e for e in train_items if e["page"] > 0]  # lines from the 1931 letter pages
    train_items = train_items + ata * (args.ataturk_weight - 1)
    # separates the lines for choosing the best reader from the two final tests
    check = [e for e in items if e["page"] in CHECK_PAGES or e["page"] == -1]  # Atatürk page 18 + other writers
    test = [e for e in items if e["page"] in TEST_PAGES]
    others = other_writers()
    # shows how many lines are in each group
    print(f"Atatürk lines: train {len(train_items)}, check {len(check)}, test {len(test)}; other writers (test only): {len(others)}")

    # opens the starting reader and shows how often it gets letters wrong on both tests
    model = load_model(HERE / args.start).to(args.device)
    print(f"BEFORE: Atatürk test CER {score(model, test):.3f}   other writers CER {score(model, others):.3f}", flush=True)
    # starts the clock and trains the reader with the chosen lines
    t0 = time.time()
    model = train(model, train_items, check, args.steps, lr=args.lr, out=HERE / args.out, seed=args.seed, batch_size=args.batch)
    # shows both error scores again and how many minutes training took
    print(f"AFTER:  Atatürk test CER {score(model, test):.3f}   other writers CER {score(model, others):.3f}"
          f"  ({(time.time() - t0) / 60:.0f} min)")


# starts the training and tests
if __name__ == "__main__":
    main()
