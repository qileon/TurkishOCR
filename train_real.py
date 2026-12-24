"""The training loop for real handwriting.

train_ataturk.py, which made the app's network, uses train(), change() and score() from this file.
Each step mixes 80% real lines (most of them slightly changed: tilt, slant, stretch, blur, thicker or
thinner pen) with 20% drawn lines, so the model does not forget what it knew.

The program at the bottom was our first experiment with real lines (data/real_lines/checked.json). It is not
used any more: those lines come from TurkishOCR-Bench, which is only for testing, and no later network goes on
from that experiment.

Usage of the old experiment (from the project folder):
    python train_real.py                 general model: train pages -> models/real_training.pt
    python train_real.py --adapt         "learn this writer": for each test page, learn from the
                                         first half of its lines and read the second half
"""

# loads the tools for reading files, random numbers, pictures and the learning model
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn

from metrics import edit_distance
from own_reader import INDEX, batch_tensors, encode, load_model, prepare, read_lines, to_tensor
from train_reader import TextSource, random_line

# folders and page names: test pages are never used for training
HERE = Path(__file__).resolve().parent
LINES = HERE / "data" / "real_lines"
TEST_PAGES = {"hw-37", "hw-16", "hw-10", "hw-41"}
CHECK_PAGES = {"hw-43"}  # used to pick the best model during training, never for training


# loads the checked real lines (picture and correct text)
def load_lines():
    # reads the list of lines
    items = json.loads((LINES / "checked.json").read_text(encoding="utf-8"))
    # opens each picture and keeps only the letters the model knows
    for e in items:
        e["gray"] = np.asarray(Image.open(LINES / e["file"]).convert("L"))
        e["text"] = "".join(c for c in e["text"] if c in INDEX)  # signs the model cannot write are left out
    return items


# makes a slightly different copy of a line so the model learns more than one look
def change(gray, rng):
    """A slightly different copy of a real line, so the model cannot just remember the picture.
    Like the open handwriting readers (PyLaia, Kraken): tilt, slant, stretch, a wavy line,
    thicker or thinner pen, blur and light. Some copies stay as they are."""
    # sometimes keeps the line unchanged
    if rng.random() < 0.15:
        return prepare(gray)
    img = Image.fromarray(gray)
    # sometimes makes the pen look thicker or thinner
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.MinFilter(3) if rng.random() < 0.5 else ImageFilter.MaxFilter(3))
    if rng.random() < 0.6:  # slant: lean the letters to the left or right
        k = rng.uniform(-0.35, 0.35)
        w, h = img.size
        extra = int(abs(k) * h)
        img = img.transform((w + extra, h), Image.AFFINE, (1, k, -extra if k > 0 else 0, 0, 1, 0),
                            resample=Image.BICUBIC, fillcolor=255)
    # tilts the line a tiny bit
    img = img.rotate(rng.uniform(-2, 2), resample=Image.BICUBIC, expand=True, fillcolor=255)
    # stretches or squeezes the line sideways
    w, h = img.size
    img = img.resize((max(int(w * rng.uniform(0.85, 1.15)), 8), h), Image.BICUBIC)
    arr = np.asarray(img, np.float32)
    # sometimes makes the writing wavy
    if rng.random() < 0.5:  # wavy line: move each column up or down a little
        amp, period, phase = rng.uniform(0.5, 2.5), rng.uniform(40, 160), rng.uniform(0, 6.3)
        shifts = (amp * np.sin(np.arange(arr.shape[1]) / period * 6.283 + phase)).round().astype(int)
        padded = np.pad(arr, ((3, 3), (0, 0)), constant_values=255)
        arr = np.stack([padded[3 - s_: 3 - s_ + arr.shape[0], x] for x, s_ in enumerate(shifts)], axis=1)
    img = Image.fromarray(arr.astype(np.uint8))
    # sometimes blurs the picture
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    # changes brightness and contrast a little, then returns the line ready for the model
    arr = np.asarray(img, np.float32)
    arr = np.clip((arr - 128) * rng.uniform(0.8, 1.2) + 128 + rng.uniform(-15, 15), 0, 255)
    return prepare(arr.astype(np.uint8))


# tests the model: returns the share of wrong letters (lower is better)
def score(model, items):
    # nothing to read: no score
    if not items:
        return float("nan")
    # switches the model to test mode
    model.eval()
    # lets the model read every line
    preds = read_lines(model, [e["gray"] for e in items])
    # counts the mistakes compared with the correct text
    return sum(edit_distance(e["text"], p) for e, p in zip(items, preds)) / sum(len(e["text"]) for e in items)


# teaches the model: shows it many lines again and again and keeps the best version
def train(model, train_items, check_items, steps, lr, out=None, log_every=50, real_share=0.8, seed=1, batch_size=16):
    # sets up random numbers, the computer part to use, and the source of drawn lines
    rng = random.Random(seed)
    dev = next(model.parameters()).device  # the graphics card if the model was moved there
    source = TextSource("train")
    # sets up the learner that adjusts the model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # The learning rate falls slowly to a tenth of its start (cosine), so the last steps make small, careful changes.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr / 10)
    # the loss measures how wrong the model's reading is
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    # remembers the best score so far
    best, best_state = score(model, check_items) if check_items else 9.0, None
    resume = Path(str(out) + ".resume") if out else None  # every 500 steps: everything needed to go on later
    first = 1
    # if an earlier run was stopped, continues from where it stopped
    if resume and resume.exists():
        r = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(r["model"]); opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"])
        rng.setstate(r["rng"]); best, best_state, first = r["best"], r["best_state"], r["step"] + 1
        print(f"resumed at step {first}", flush=True)
    # every step teaches the model with one small batch of lines
    for step in range(first, steps + 1):
        # builds a batch: mostly real lines, some drawn lines
        grays, texts = [], []
        for _ in range(batch_size):
            if rng.random() < real_share:
                e = rng.choice(train_items)
                grays.append(change(e["gray"], rng))
                texts.append(e["text"])
            else:
                g, t = random_line(source, rng)
                if all(c in INDEX for c in t):
                    grays.append(g)
                    texts.append(t)
        # turns the pictures and texts into numbers for the model
        batch, widths = batch_tensors([to_tensor(g) for g in grays])
        targets = torch.cat([torch.tensor(encode(t)) for t in texts])
        lengths = torch.tensor([len(encode(t)) for t in texts])
        # the model reads the batch and we measure its mistakes
        model.train()
        logp = model(batch.to(dev)).log_softmax(-1).permute(1, 0, 2)
        loss = ctc(logp, targets.to(dev), model.out_lengths(widths).to(dev), lengths.to(dev))
        # changes the model a little so it makes fewer mistakes
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        # every few steps: tests the model on the check page and saves it if it is the best so far
        if check_items and step % log_every == 0:
            s = score(model, check_items)
            if s < best:
                best, best_state = s, {k: v.clone() for k, v in model.state_dict().items()}
                if out:  # save at once, so a power cut does not lose the best network
                    torch.save(best_state, out)
            print(f"step {step:5d}  loss {loss.item():.3f}  check-page CER {s:.3f}  best {best:.3f}", flush=True)
        # every 500 steps: saves everything so training can continue later
        if resume and step % 500 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "rng": rng.getstate(), "best": best, "best_state": best_state, "step": step}, resume)
    # at the end, goes back to the best version of the model
    if best_state is not None:
        model.load_state_dict(best_state)
    # saves the final model
    if out:
        torch.save(model.state_dict(), out)
    if resume and resume.exists():
        resume.unlink()  # finished: the resume point is not needed any more
    return model


# the old experiment (see the top of this file): reads the options, loads the lines and starts training
def main():
    # reads the options typed on the command line
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--adapt", action="store_true")
    parser.add_argument("--start", default=None, help="network to go on from (default: models/crnn.pt)")
    parser.add_argument("--out", default="models/real_training.pt")
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    # keeps one processor free so the computer stays usable
    torch.set_num_threads(max(torch.get_num_threads() - 1, 2))
    # loads the lines and splits them into test, check and training groups
    items = load_lines()
    test = [e for e in items if e["page"] in TEST_PAGES]
    check = [e for e in items if e["page"] in CHECK_PAGES]
    train_items = [e for e in items if e["page"] not in TEST_PAGES | CHECK_PAGES]
    # prints how many lines are in each group
    print(f"real lines: train {len(train_items)}, check {len(check)}, test {len(test)}")

    # normal mode: trains one general model
    if not args.adapt:
        # loads the model to start from
        base = load_model(HERE / args.start) if args.start else load_model(HERE / "models" / "crnn.pt")
        # prints the score before training
        print(f"BEFORE: test CER {score(base, test):.3f}")
        t0 = time.time()
        # trains the model
        model = train(base, train_items, check, args.steps, lr=args.lr, out=HERE / args.out)
        # prints the score after training
        print(f"AFTER: test CER {score(model, test):.3f}  ({(time.time() - t0) / 60:.0f} min)")
        return

    # learn this writer: per test page, first half of the lines to learn, second half to read
    general = HERE / "models" / "real_training.pt"
    total_before = total_after = total_chars = 0
    # goes through each test page
    for page in sorted(TEST_PAGES):
        lines = [e for e in test if e["page"] == page]
        # splits the lines: first half to learn from, second half to read
        half = len(lines) // 2
        learn, read = lines[:half], lines[half:]
        # starts again from the general model for every page
        model = load_model(general)
        chars = sum(len(e["text"]) for e in read)
        # score before learning this writer
        before = score(model, read) * chars
        # learns from the first half
        model = train(model, learn, [], steps=150, lr=1e-4, real_share=0.9)
        # score after learning
        after = score(model, read) * chars
        # prints the result for this page
        print(f"{page}: learned from {len(learn)} lines, read {len(read)}: CER {before / chars:.3f} -> {after / chars:.3f}")
        total_before, total_after, total_chars = total_before + before, total_after + after, total_chars + chars
    # prints the overall result
    print(f"ALL TEST PAGES, learn this writer: CER {total_before / total_chars:.3f} -> {total_after / total_chars:.3f}")


# starts the program when the file is run
if __name__ == "__main__":
    main()
