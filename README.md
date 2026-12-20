<p align="center">
  <a href="https://github.com/qileon/TurkishOCR/releases/latest/download/TurkishOCR-Windows.zip">
    <img src="assets/icon.png" alt="Download TurkishOCR" width="140"/>
  </a>
</p>

<p align="center">
  <b>Click the icon to download (Windows)</b><br><sub>Unzip it and open TurkishOCR.exe. The reader opens in your browser and works offline.</sub>
</p>

---

# TurkishOCR

A Windows app that reads Turkish handwriting. Drop a photo or scan of a hand-written letter or note,
and the text appears next to it, ready to copy or save. Everything runs on your own computer: nothing is
uploaded anywhere.

The reader is a small neural network I designed and trained myself. No ready-made OCR is used inside it.

---

## About the Project

Old letters, notebooks and family papers in Turkish are often only on paper. Typing them out by hand takes a
long time, and the well-known OCR tools are made for printed text: on Turkish handwriting they get most words
wrong.

So I built my own reader for Turkish handwriting and trained it on real hand-written Turkish, from Atatürk's
1931 letter to everyday school notes from many different people.

---

## Features

- Drag and drop a JPG, PNG, WEBP or PDF
- The whole page is read at once, the text comes back as paragraphs
- Copy the text or save it as a .txt file
- Shadows removed and tilted pages turned straight automatically
- Works offline, nothing leaves your computer

---

## How It Reads a Page

1. **Clean**: the paper becomes white and the ink dark, shadows go away, a tilted page is turned straight.
2. **Find the lines**: the page is cut into its lines of writing.
3. **Read**: a CRNN reads every line: convolution layers find the shapes of the letters, a bidirectional
   LSTM reads them from left to right, and CTC turns that into text.
4. **Ensemble (optional)**: several differently trained versions of the network can read the same line and
   average their guesses. The current release reads with one network (v13), which on its own beats the earlier
   three-network ensemble.
5. **Dictionary-assisted decoding**: a beam search keeps several possible readings of each line and picks the
   one that looks most like real Turkish, using a Turkish character language model and a dictionary of about
   91,000 Turkish words (with a word analyser for word endings). This is what turns "lusiferaz enzimi" from a
   guess into the right words.
6. **Join**: the lines are joined back into paragraphs, and words broken with a hyphen are joined.

---

## Results

Measured on hand-written lines the network never saw while training. "Right" is the share of characters, or
of whole words, read exactly right (one wrong letter makes the whole word wrong).

| Reader | Size | Atatürk's letter: characters | Atatürk's letter: words | Other people's notes: characters | Other people's notes: words |
|---|---|---|---|---|---|
| Tesseract (Turkish) | | 16% | 0% | 66% | 3% |
| EasyOCR (Turkish) | | 22% | 0% | 64% | 7% |
| Qwen2.5-VL 3B | 3 billion parameters | 45% | 0% | 71% | 35% |
| **TurkishOCR** | **1.2 million parameters** | **87%** | **56%** | **86%** | **53%** |

TurkishOCR is about 2,500 times smaller than Qwen2.5-VL and runs on an ordinary laptop.

---

## How It Was Trained

- **Real handwriting from many people.** About 880 hand-written Turkish lines from more than 40 writers:
  Atatürk's 1931 letter and other Atatürk documents, letters, and school notes.
  Going from 155 to 880 real lines raised the characters read right on new writers from 49% to 71%.
- **Data augmentation.** Each time the network sees a line it is changed a little: slant, tilt, stretch,
  wavy lines, thicker or thinner pen, blur, light. So it learns the letters, not the pictures.
- **Step by step.** Each version learns on top of the previous one: first computer-drawn lines in handwriting
  fonts, then real handwriting.
- **A fair check set.** Pages by writers the network never trained on decide which version is kept.
- **Language model and dictionary.** About 2.3 million words of Turkish: Nutuk, Atatürk's speeches,
  the 1931 history books and 8,000 Turkish Wikipedia articles. A bigger language model raised whole words
  right on new writers from 29% to 36%. Sentences from the test pages are kept out, so the tests stay fair.
- **Hardware.** One laptop graphics card (RTX 3060, 6 GB).

What did not help: 64-pixel lines instead of 32, reading each line several times with a thinner and thicker
pen, and a shortest-path line cutter.

---

## Sources

- Atatürk's 1931 letter and other Atatürk documents: public domain, Wikimedia Commons. Transcriptions:
  Turkish Wikisource (CC BY-SA 4.0).
- Language model text: Nutuk, TBMM speeches and the 1931 Tarih books (public domain, Turkish Wikisource),
  Turkish Wikipedia (CC BY-SA 4.0).
- Checking whether a word is real Turkish, with its endings: the open-source zeyrek library.

