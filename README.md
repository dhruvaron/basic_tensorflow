# Character-Level Country Lyrics Transformer

A from-scratch PyTorch implementation of a small Transformer language model, trained on country music lyrics scraped from Genius.

## What this is

A ~14M parameter character-level Transformer language model built from scratch in PyTorch, trained on ~4.3MB of cleaned country music lyrics from 25 modern country artists. The project was built as a learning exercise in understanding how modern language models work end-to-end, from data collection through architecture design through training dynamics to text generation.

The model can produce 200-300 characters of recognizable country-style lyrics before the generation degrades into character soup: a characteristic limit of tiny from-scratch language models on modest data volumes.

## Example output

Prompt: `[verse 1]\n`
[verse 1]
always had a woman with something to turn me on
i don't wanna be a love since they thought i'd be gone
and the way it burns around here, since it burns in a love set so far
i guess i'm always working on the dirt road

(Output then drifts into non-words; see "Limitations" below.)

## Architecture

Standard GPT-style Transformer decoder:

- Character-level tokenization (vocab size 60)
- Learned token + positional embeddings
- 8 Transformer blocks with Pre-LN, each containing:
  - Multi-head causal self-attention (6 heads, 64 head dim)
  - Position-wise feedforward (4× expansion with ReLU)
  - Residual connections around both sublayers
- Final LayerNorm + linear projection to vocabulary logits

Key hyperparameters: `embed_dim=384`, `num_blocks=8`, `max_seq_len=512`,
`dropout=0.15`. Total parameters: ~14.4M.

## Data pipeline

Five stages, each a standalone script:

1. **`scrape_lyrics.py`** — pulls lyrics from the Genius API for 25 modern country artists (Morgan Wallen, Luke Combs, Zach Bryan, Taylor Swift, etc.), capped at 150 songs per artist. Saves raw text files per song.

2. **`clean_lyrics.py`** — normalizes Unicode, strips Cyrillic lookalikes used as anti-scraping watermarks, standardizes section headers, removes rare characters, and deduplicates near-identical songs. Produces a concatenated corpus with `<|endofsong|>` separators between songs.

3. **`tokenize_corpus.py`** — builds character vocabulary, encodes the corpus as integer arrays, splits into train/val/test (80/10/10).

4. **`train.py`** — trains the model with AdamW, linear warmup + cosine decay learning rate schedule, gradient clipping, periodic validation and sample generation. Saves checkpoints every 2500 steps.

5. **`generate.py`** — loads a trained checkpoint and generates text with configurable temperature, top-k, top-p (nucleus) sampling, and repetition penalty.

## Results

Training ran for ~5000 steps on an Apple M4 MacBook Pro (MPS backend).
Val loss bottomed out at 1.10 (perplexity 3.02); training was stopped early
due to visible overfitting past step 6000.

| Metric | Value |
|--------|-------|
| Training corpus size | 4.3M characters (~2,717 songs after dedup) |
| Vocabulary size | 60 characters |
| Model parameters | 14.4M |
| Final train loss | 0.91 |
| Final val loss | 1.10 |
| Val perplexity | 3.02 |
| Training time | ~30 min to reach optimal checkpoint |

## Limitations

Being honest about what this model can't do, because they're interesting:

**Short coherent output.** The model produces 150-300 characters of lyric-like text before quality degrades. This is characteristic of small character-level models on limited data — there isn't enough capacity/data to maintain long-range consistency during autoregressive generation.

**Overfitting dynamics.** The model reached minimum val loss at step ~6000 and began memorizing training patterns beyond that. The corpus (4.3M chars) is undersized for a 14M-parameter model; the standard heuristic of 20× more tokens than parameters would suggest needing ~300M characters.

**Distributional brittleness.** Once generation drifts slightly off the
training distribution, it cannot recover. This manifests as sudden collapse into repeated character fragments.

These aren't bugs; they're the expected behavior of tiny from-scratch language
models. Fixing them would require significantly more data, a larger model
(with proportionally more data), or a pretrained model as a starting point.

## Reproducing this

The project assumes macOS with Python 3.12 and PyTorch (MPS backend for Apple Silicon). Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

You'll need a Genius API access token. Create one at
https://genius.com/api-clients and put it in a `.env` file:

Then run the pipeline in order:

```bash
python src/scrape_lyrics.py      # ~2 hours, scrapes 25 artists
python src/clean_lyrics.py       # ~30 seconds, cleans and deduplicates
python src/tokenize_corpus.py    # ~5 seconds, builds vocab and encodes
python src/train.py              # ~30 minutes to optimal checkpoint
python src/generate.py           # generate lyrics
```

## Project structure
.
├── data/
│   ├── raw/                 # scraped lyrics, organized by artist (gitignored)
│   ├── cleaned/             # per-artist cleaned files (gitignored)
│   ├── checkpoints/         # trained model checkpoints (gitignored)
│   ├── corpus.txt           # concatenated cleaned corpus (gitignored)
│   ├── vocab.json           # character-to-ID mapping
│   ├── {train,val,test}.npy # tokenized splits
│   └── tokenizer_info.json  # metadata
├── src/
│   ├── scrape_lyrics.py
│   ├── clean_lyrics.py
│   ├── tokenize_corpus.py
│   ├── model.py             # Transformer architecture
│   ├── train.py             # training loop
│   └── generate.py          # text generation with sampling strategies
├── .env                     # API credentials (gitignored)
├── .gitignore
├── requirements.txt
└── README.md

## Design decisions worth noting

A few non-obvious choices explained:

- **Character-level tokenization** rather than subword. Simpler pipeline (no separate tokenizer training), forces the model to learn word structure from scratch, keeps vocabulary small (60 vs. 30,000+) which saves parameters on a small model. Tradeoff: longer sequences needed to represent the same content.

- **Pre-LN architecture** (LayerNorm before each sublayer) rather than Post-LN. Used by GPT-2 onward; much easier to train stably without careful warmup tricks.

- **Random window sampling** for training batches rather than sequential or shuffled. Simple, effective, sufficient diversity for a flat corpus.

- **Separate config dataclasses** (`ModelConfig` and `TrainConfig`) so that architecture and training hyperparameters are independently controllable. Model config is saved with checkpoints for reproducibility.

- **No mixed precision.** MPS support is spotty in PyTorch; fp32 training is fast enough for our scale and avoids compatibility issues.

## License

Personal learning project; not for redistribution. Training data was scraped
from Genius for personal use only. Model weights and outputs are not
commercially licensed.

