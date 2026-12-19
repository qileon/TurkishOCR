"""Sprint 3: teach our network real Turkish handwriting with Atatürk's 1931 letter.

The letter (21 handwritten pages) is public domain; its text comes from Turkish Wikisource.
We start from our Sprint 2 network (models/crnn.pt, trained only on drawn lines) and train it on
the checked line pictures of the letter (data/ataturk/checked_texts.py).

Pages 15, 19, 20 and 21 are kept for the test and page 18 for choosing the best network,
so the test lines are never used for training.
We also read the checked lines of the TurkishOCR-Bench notes (other writers). That data set is
only for testing (it must not be used for training), so we only measure on it.

Usage (from the Sprint3-Project folder):
    python train_ataturk.py --steps 1500
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from own_reader import INDEX, load_model
from train_real import score, train

HERE = Path(__file__).resolve().parent
LINES = HERE / "data" / "ataturk" / "lines"
TEST_PAGES = {15, 19, 20, 21}
CHECK_PAGES = {18}
# Check pages from other writers too, so training keeps the network that reads everyone best, not
# only Atatürk. Whole pages are held out (never trained on): notebook notes from four other writers.
CHECK_USER_PAGES = {"u78n", "u80n", "u81n", "u84n", "u86n"}  # pages no network had seen when we chose them


def ataturk_lines():
    sys.path.insert(0, str(HERE / "data" / "ataturk"))
    from checked_texts import EXTRA, LINES as CHECKED

    items = []
    for page, lines in CHECKED.items():
        for number, text in lines.items():
            gray = np.asarray(Image.open(LINES / f"letter-1931-p{page:02d}-{number:02d}.png").convert("L"))
            items.append({"page": page, "gray": gray, "text": "".join(c for c in text if c in INDEX)})
    import runpy  # Turkish written by hand: notebook, signs, labels (data/hand)
    hand = runpy.run_path(str(HERE / "data" / "hand" / "checked_texts.py"))
    HAND, SIGNS = hand["LINES"], {}  # signs and placards are not used for training
    hand_dir = HERE / "data" / "hand" / "lines"
    pages_file = HERE / "data" / "hand" / "page_texts.json"  # pen-on-paper pages cut by cut_pages.py
    PAGE_LINES = json.loads(pages_file.read_text(encoding="utf-8")) if pages_file.exists() else {}
    user = runpy.run_path(str(HERE / "data" / "hand" / "user_texts.py"))["LINES"]  # photos the team collected
    USER_LINES = {f"../user_lines/{p}-{k:02d}": t for p, d in user.items() for k, t in d.items()}
    for name, text in {**HAND, **SIGNS, **PAGE_LINES, **USER_LINES}.items():
        gray = np.asarray(Image.open(hand_dir / f"{name}.png").convert("L"))
        held_out = name.startswith("../user_lines/") and name.split("/")[-1].rsplit("-", 1)[0] in CHECK_USER_PAGES
        items.append({"page": -1 if held_out else 0, "gray": gray, "text": "".join(c for c in text if c in INDEX)})
    for name, lines in EXTRA.items():  # more pages, always for training (page number 0)
        for number, text in lines.items():
            gray = np.asarray(Image.open(LINES / f"{name}-{number:02d}.png").convert("L"))
            items.append({"page": 0, "gray": gray, "text": "".join(c for c in text if c in INDEX)})
    return drop_test_lookalikes(items)


def drop_test_lookalikes(items):
    """Never train on a line that matches a test line (pictures found online can be the same page as a test page)."""
    import difflib, json
    tests = [e["text"].lower() for e in json.loads((HERE / "data/real_lines/checked.json").read_text(encoding="utf-8"))]
    keep = []
    for e in items:
        t = e["text"].lower()
        same = e["page"] == 0 and len(t) > 8 and any(
            difflib.SequenceMatcher(None, t, x).quick_ratio() > 0.8 and difflib.SequenceMatcher(None, t, x).ratio() > 0.8
            for x in tests)
        if not same:
            keep.append(e)
    return keep


def other_writers():
    """The checked lines of the handwritten notes: used only to measure."""
    folder = HERE / "data" / "real_lines"
    items = json.loads((folder / "checked.json").read_text(encoding="utf-8"))
    for e in items:
        e["gray"] = np.asarray(Image.open(folder / e["file"]).convert("L"))
        e["text"] = "".join(c for c in e["text"] if c in INDEX)
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--out", default="models/ataturk_training.pt")
    parser.add_argument("--start", default="models/crnn.pt", help="network to go on from")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cpu", help="cuda = train on the graphics card (much faster)")
    parser.add_argument("--batch", type=int, default=16, help="lines per training step")
    parser.add_argument("--seed", type=int, default=1, help="a different seed gives a different network (for the ensemble)")
    args = parser.parse_args()

    items = ataturk_lines()
    train_items = [e for e in items if e["page"] not in TEST_PAGES | CHECK_PAGES | {-1}]
    check = [e for e in items if e["page"] in CHECK_PAGES or e["page"] == -1]  # Atatürk page 18 + other writers
    test = [e for e in items if e["page"] in TEST_PAGES]
    others = other_writers()
    print(f"Atatürk lines: train {len(train_items)}, check {len(check)}, test {len(test)}; other writers (test only): {len(others)}")

    model = load_model(HERE / args.start).to(args.device)
    print(f"BEFORE: Atatürk test CER {score(model, test):.3f}   other writers CER {score(model, others):.3f}", flush=True)
    t0 = time.time()
    model = train(model, train_items, check, args.steps, lr=args.lr, out=HERE / args.out, seed=args.seed, batch_size=args.batch)
    print(f"AFTER:  Atatürk test CER {score(model, test):.3f}   other writers CER {score(model, others):.3f}"
          f"  ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
