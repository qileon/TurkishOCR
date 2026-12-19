"""Read a whole page: picture in, plain text out.

This is what the website uses. The user only gives a photo or a scan. We:
1. make the ink dark and the paper white, remove shadows and straighten the page,
2. cut the page into lines (the user never sees this step),
3. let our networks read every line together with the Turkish language model,
4. join the lines back into normal paragraphs.
"""
import io
import pickle
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from clean_photo import remove_shadows, straighten  # noqa: E402
from lm_decode import CharLM, read_lines_ensemble_lm, turkish_texts  # noqa: E402
from own_reader import load_model, split_lines_valleys  # noqa: E402

# The networks that read together. Every one was trained by us (train_ataturk.py).
MODELS = ["models/ataturk_v6.pt", "models/ataturk_v9.pt", "models/ataturk_v10.pt"]  # best balance with the Wikipedia language model
LM_FILE = HERE / "models" / "turkish_lm_wiki.pkl"  # with 8,000 Turkish Wikipedia articles: more words right on everyday notes
MAX_SIDE = 1800  # bigger pictures are made smaller first; this is enough for handwriting


class PageReader:
    def __init__(self):
        self.models = [load_model(HERE / m) for m in MODELS if (HERE / m).exists()]
        if not self.models:
            raise FileNotFoundError("No model files found in the models folder.")
        if LM_FILE.exists():
            with open(LM_FILE, "rb") as f:
                self.lm = pickle.load(f)
        else:  # build it from the Turkish texts in data/lm_text (about 10 seconds)
            self.lm = CharLM(6).train(turkish_texts())

    # ---------- 1. picture ----------

    @staticmethod
    def open_picture(data, filename=""):
        """Bytes of a JPG, PNG, WEBP or PDF file -> list of RGB pictures (one per page)."""
        if filename.lower().endswith(".pdf") or data[:4] == b"%PDF":
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(data)
            return [pdf[i].render(scale=2.5).to_pil().convert("RGB") for i in range(len(pdf))]
        return [ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")]

    @staticmethod
    def clean(rgb):
        """Ink becomes dark, paper white; shadows go away and the page is turned straight."""
        gray = np.asarray(rgb).min(axis=2).astype(np.uint8)  # blue or black ink is dark in at least one colour
        scale = min(1.0, MAX_SIDE / max(gray.shape))
        img = Image.fromarray(gray).resize((max(int(gray.shape[1] * scale), 1), max(int(gray.shape[0] * scale), 1)))
        return np.asarray(straighten(np.asarray(remove_shadows(img))))

    # ---------- 2. lines ----------

    def lines(self, rgb):
        return split_lines_valleys(self.clean(rgb))

    # ---------- 3. reading ----------

    def read_lines(self, grays, progress=None, chunk=4):
        texts = []
        for start in range(0, len(grays), chunk):
            texts += read_lines_ensemble_lm(self.models, grays[start:start + chunk], self.lm)
            if progress:
                progress(min(start + chunk, len(grays)), len(grays))
        return texts

    # ---------- 4. text ----------

    @staticmethod
    def to_paragraphs(texts):
        """Join the read lines into normal text. A word broken with '-' at the end of a line is joined
        again. A short line that ends a sentence ends the paragraph."""
        # ruled or dotted paper lines can come out as "nununu..."; take such repeats away
        texts = [re.sub(r"\s*\S*?(\w{1,3}?)\1{3,}\S*", "", t) for t in texts]
        lines = [t.strip() for t in texts if len(re.sub(r"\W", "", t)) >= 2]
        if not lines:
            return ""
        longest = max(len(t) for t in lines)
        paragraphs, current = [], ""
        for t in lines:
            if current.endswith("-") and t[:1].islower():
                current = current[:-1] + t
            else:
                current = f"{current} {t}".strip()
            if t[-1:] in ".!?:;" and len(t) < 0.7 * longest:
                paragraphs.append(current)
                current = ""
        if current:
            paragraphs.append(current)
        return "\n\n".join(paragraphs)

    def read(self, data, filename="", progress=None):
        """The whole thing: file bytes -> text."""
        pages = [self.lines(p) for p in self.open_picture(data, filename)]
        total = sum(len(p) for p in pages)
        done = [0]

        def step(n, _):
            if progress:
                progress(done[0] + n, total)

        out = []
        for grays in pages:
            texts = self.read_lines(grays, step)
            done[0] += len(grays)
            out.append(self.to_paragraphs(texts))
        return "\n\n".join(t for t in out if t)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    reader = PageReader()
    path = Path(sys.argv[1])
    print(reader.read(path.read_bytes(), path.name, lambda n, t: print(f"line {n} of {t}", file=sys.stderr)))
