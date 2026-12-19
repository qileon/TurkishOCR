"""Sprint 3: teach our model real handwriting.

We go on from our model trained on drawn lines (models/crnn.pt) and train it with real
handwritten lines (data/real_lines/checked.json: line pictures from real pages, each text
checked by looking at the picture). Pages are split, so test pages are never seen in training.

Each step mixes 80% real lines (slightly changed every time: tilt, stretch, blur, thicker or
thinner pen) with 20% drawn lines, so the model does not forget what it knew.

Usage (from the Sprint3-Project folder):
    python train_real.py                 general model: train pages -> models/real_training.pt
    python train_real.py --adapt         "learn this writer": for each test page, learn from the
                                         first half of its lines and read the second half
"""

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
from own_reader import CRNN, INDEX, batch_tensors, encode, load_model, prepare, read_lines, to_tensor
from train_reader import TextSource, random_line

HERE = Path(__file__).resolve().parent
LINES = HERE / "data" / "real_lines"
TEST_PAGES = {"hw-37", "hw-16", "hw-10", "hw-41"}
CHECK_PAGES = {"hw-43"}  # used to pick the best model during training, never for training


def load_lines():
    items = json.loads((LINES / "checked.json").read_text(encoding="utf-8"))
    for e in items:
        e["gray"] = np.asarray(Image.open(LINES / e["file"]).convert("L"))
        e["text"] = "".join(c for c in e["text"] if c in INDEX)  # signs the model cannot write are left out
    return items


def change(gray, rng):
    """A slightly different copy of a real line, so the model cannot just remember the picture.
    Like the open handwriting readers (PyLaia, Kraken): tilt, slant, stretch, a wavy line,
    thicker or thinner pen, blur and light. Some copies stay as they are."""
    if rng.random() < 0.15:
        return prepare(gray)
    img = Image.fromarray(gray)
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.MinFilter(3) if rng.random() < 0.5 else ImageFilter.MaxFilter(3))
    if rng.random() < 0.6:  # slant: lean the letters to the left or right
        k = rng.uniform(-0.35, 0.35)
        w, h = img.size
        extra = int(abs(k) * h)
        img = img.transform((w + extra, h), Image.AFFINE, (1, k, -extra if k > 0 else 0, 0, 1, 0),
                            resample=Image.BICUBIC, fillcolor=255)
    img = img.rotate(rng.uniform(-2, 2), resample=Image.BICUBIC, expand=True, fillcolor=255)
    w, h = img.size
    img = img.resize((max(int(w * rng.uniform(0.85, 1.15)), 8), h), Image.BICUBIC)
    arr = np.asarray(img, np.float32)
    if rng.random() < 0.5:  # wavy line: move each column up or down a little
        amp, period, phase = rng.uniform(0.5, 2.5), rng.uniform(40, 160), rng.uniform(0, 6.3)
        shifts = (amp * np.sin(np.arange(arr.shape[1]) / period * 6.283 + phase)).round().astype(int)
        padded = np.pad(arr, ((3, 3), (0, 0)), constant_values=255)
        arr = np.stack([padded[3 - s_: 3 - s_ + arr.shape[0], x] for x, s_ in enumerate(shifts)], axis=1)
    img = Image.fromarray(arr.astype(np.uint8))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    arr = np.asarray(img, np.float32)
    arr = np.clip((arr - 128) * rng.uniform(0.8, 1.2) + 128 + rng.uniform(-15, 15), 0, 255)
    return prepare(arr.astype(np.uint8))


def score(model, items):
    model.eval()
    preds = read_lines(model, [e["gray"] for e in items])
    return sum(edit_distance(e["text"], p) for e, p in zip(items, preds)) / sum(len(e["text"]) for e in items)


def train(model, train_items, check_items, steps, lr, out=None, log_every=50, real_share=0.8, seed=1, batch_size=16):
    rng = random.Random(seed)
    dev = next(model.parameters()).device  # the graphics card if the model was moved there
    source = TextSource("train")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # The learning rate falls slowly to a tenth of its start (cosine), so the last steps make small, careful changes.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr / 10)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    best, best_state = score(model, check_items) if check_items else 9.0, None
    for step in range(1, steps + 1):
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
        batch, widths = batch_tensors([to_tensor(g) for g in grays])
        targets = torch.cat([torch.tensor(encode(t)) for t in texts])
        lengths = torch.tensor([len(encode(t)) for t in texts])
        model.train()
        logp = model(batch.to(dev)).log_softmax(-1).permute(1, 0, 2)
        loss = ctc(logp, targets.to(dev), model.out_lengths(widths).to(dev), lengths.to(dev))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if check_items and step % log_every == 0:
            s = score(model, check_items)
            if s < best:
                best, best_state = s, {k: v.clone() for k, v in model.state_dict().items()}
                if out:  # save at once, so a power cut does not lose the best network
                    torch.save(best_state, out)
            print(f"step {step:5d}  loss {loss.item():.3f}  check-page CER {s:.3f}  best {best:.3f}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    if out:
        torch.save(model.state_dict(), out)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--adapt", action="store_true")
    parser.add_argument("--start", default=None, help="network to go on from (default: models/crnn.pt)")
    parser.add_argument("--out", default="models/real_training.pt")
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    torch.set_num_threads(max(torch.get_num_threads() - 1, 2))
    items = load_lines()
    test = [e for e in items if e["page"] in TEST_PAGES]
    check = [e for e in items if e["page"] in CHECK_PAGES]
    train_items = [e for e in items if e["page"] not in TEST_PAGES | CHECK_PAGES]
    print(f"real lines: train {len(train_items)}, check {len(check)}, test {len(test)}")

    if not args.adapt:
        base = load_model(HERE / args.start) if args.start else load_model(HERE / "models" / "crnn.pt")
        print(f"BEFORE: test CER {score(base, test):.3f}")
        t0 = time.time()
        model = train(base, train_items, check, args.steps, lr=args.lr, out=HERE / args.out)
        print(f"AFTER: test CER {score(model, test):.3f}  ({(time.time() - t0) / 60:.0f} min)")
        return

    # learn this writer: per test page, first half of the lines to learn, second half to read
    general = HERE / "models" / "real_training.pt"
    total_before = total_after = total_chars = 0
    for page in sorted(TEST_PAGES):
        lines = [e for e in test if e["page"] == page]
        half = len(lines) // 2
        learn, read = lines[:half], lines[half:]
        model = load_model(general)
        chars = sum(len(e["text"]) for e in read)
        before = score(model, read) * chars
        model = train(model, learn, [], steps=150, lr=1e-4, real_share=0.9)
        after = score(model, read) * chars
        print(f"{page}: learned from {len(learn)} lines, read {len(read)}: CER {before / chars:.3f} -> {after / chars:.3f}")
        total_before, total_after, total_chars = total_before + before, total_after + after, total_chars + chars
    print(f"ALL TEST PAGES, learn this writer: CER {total_before / total_chars:.3f} -> {total_after / total_chars:.3f}")


if __name__ == "__main__":
    main()
