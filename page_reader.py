"""Read a whole page: picture in, plain text out.

This is what the website uses. The user only gives a photo or a scan. We:
1. make the ink dark and the paper white, remove shadows and straighten the page,
2. cut the page into lines (the user never sees this step),
3. let our network read every line with the help of the Turkish language model,
4. join the lines back into normal paragraphs.
"""
# loads the tools for files, text matching, number arrays and pictures, and our own helpers for cleaning photos and reading lines
import io
import pickle
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# finds the project folder so the program can locate its own files
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from clean_photo import remove_shadows, straighten  # noqa: E402
from lm_decode import CharLM, read_lines_ensemble_lm, turkish_texts  # noqa: E402
from own_reader import load_model, split_lines_valleys  # noqa: E402

# settings: which trained model to use, the Turkish language file, and the biggest picture size
# Our own networks (train_ataturk.py). If there is more than one here, they read together (an ensemble).
MODELS = ["models/ataturk_v20.pt"]  # best single network (8,681 real lines)
LM_FILE = HERE / "models" / "turkish_lm_wiki.pkl"  # with 8,000 Turkish Wikipedia articles: more words right on everyday notes
MAX_SIDE = 1800  # bigger pictures are made smaller first; this is enough for handwriting


# the main worker: takes a photo or PDF of a page and gives back the written text
class PageReader:
    # gets ready by loading the trained model and the Turkish language helper
    def __init__(self):
        # loads the trained model files that exist
        self.models = [load_model(HERE / m) for m in MODELS if (HERE / m).exists()]
        if not self.models:
            raise FileNotFoundError("No model files found in the models folder.")
        # loads the Turkish language helper (or builds it from Turkish texts if the file is missing)
        if LM_FILE.exists():
            with open(LM_FILE, "rb") as f:
                self.lm = pickle.load(f)
        else:  # build it from the Turkish texts in data/lm_text (about a minute)
            self.lm = CharLM(6).train(turkish_texts())

    # ---------- 1. picture ----------

    # opens a photo or PDF and returns one picture per page
    @staticmethod
    def open_picture(data, filename=""):
        """Bytes of a JPG, PNG, WEBP or PDF file -> list of RGB pictures (one per page)."""
        if filename.lower().endswith(".pdf") or data[:4] == b"%PDF":
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(data)
            return [pdf[i].render(scale=2.5).to_pil().convert("RGB") for i in range(len(pdf))]
        return [ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")]

    # makes the page clean: dark ink, white paper, no shadows, straight
    @staticmethod
    def clean(rgb):
        """Ink becomes dark, paper white; shadows go away and the page is turned straight."""
        # turns the color photo into shades of gray (blue or black ink stays dark)
        gray = np.asarray(rgb).min(axis=2).astype(np.uint8)  # blue or black ink is dark in at least one colour
        # shrinks very big pictures so reading stays fast
        scale = min(1.0, MAX_SIDE / max(gray.shape))
        img = Image.fromarray(gray).resize((max(int(gray.shape[1] * scale), 1), max(int(gray.shape[0] * scale), 1)))
        # removes shadows and straightens the tilted page
        return np.asarray(straighten(np.asarray(remove_shadows(img))))

    # ---------- 2. lines ----------

    # cuts the cleaned page into separate pictures, one for each line of writing
    def lines(self, rgb):
        return split_lines_valleys(self.clean(rgb))

    # ---------- 3. reading ----------

    # reads the line pictures a few at a time and returns the text of each line
    def read_lines(self, grays, progress=None, chunk=4):
        texts = []
        # reads a small group of lines
        for start in range(0, len(grays), chunk):
            texts += read_lines_ensemble_lm(self.models, grays[start:start + chunk], self.lm)
            # tells the website how far the reading has come
            if progress:
                progress(min(start + chunk, len(grays)), len(grays))
        return texts

    # ---------- 4. text ----------

    # joins the read lines into normal paragraphs
    @staticmethod
    def to_paragraphs(texts):
        """Join the read lines into normal text. A word broken with '-' at the end of a line is joined
        again. A short line that ends a sentence ends the paragraph."""
        # ruled or dotted paper lines can come out as "nununu..."; take such repeats away
        texts = [re.sub(r"\s*\S*?(\w{1,3}?)\1{3,}\S*", "", t) for t in texts]
        # drops lines that are empty or only have a stray mark
        lines = [t.strip() for t in texts if len(re.sub(r"\W", "", t)) >= 2]
        if not lines:
            return ""
        # finds the longest line, so we know which lines are short
        longest = max(len(t) for t in lines)
        paragraphs, current = [], ""
        # goes through the lines: joins broken words and ends a paragraph after a short line that ends a sentence
        for t in lines:
            if current.endswith("-") and t[:1].islower():
                current = current[:-1] + t
            else:
                current = f"{current} {t}".strip()
            if t[-1:] in ".!?:;" and len(t) < 0.7 * longest:
                paragraphs.append(current)
                current = ""
        # keeps the last unfinished paragraph
        if current:
            paragraphs.append(current)
        return "\n\n".join(paragraphs)

    # the whole job: takes the file and returns the text of every page
    def read(self, data, filename="", progress=None):
        """The whole thing: file bytes -> text."""
        # cuts every page into lines and counts all the lines
        pages = [self.lines(p) for p in self.open_picture(data, filename)]
        total = sum(len(p) for p in pages)
        done = [0]

        # passes the progress on to the website while a page is being read
        def step(n, _):
            if progress:
                progress(done[0] + n, total)

        # reads each page and turns its lines into paragraphs
        out = []
        for grays in pages:
            texts = self.read_lines(grays, step)
            done[0] += len(grays)
            out.append(self.to_paragraphs(texts))
        # joins all the pages into one text
        return "\n\n".join(t for t in out if t)


# runs only when this file is started directly: reads the picture given by the user and prints the text
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    # prints the text, and shows the progress on the screen
    reader = PageReader()
    path = Path(sys.argv[1])
    print(reader.read(path.read_bytes(), path.name, lambda n, t: print(f"line {n} of {t}", file=sys.stderr)))
