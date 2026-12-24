# Models

The files the app reads with. All of them were made for this project.

| File | What it is |
|---|---|
| `ataturk_v20.pt` | The network that reads the lines: 1.2 million parameters, trained on 8,681 lines of real handwriting |
| `turkish_lm_wiki.pkl` | The language model: it knows which letters usually follow each other in Turkish |
| `turkish_words.txt` | About 91,000 Turkish words, used to check if a reading is a real word |

The texts behind the language model and the word list are named under Sources in the main README.
