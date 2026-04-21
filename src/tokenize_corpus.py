"""
Tokenize the cleaned corpus into integer arrays ready for training.

Reads:
  - data/corpus.txt

Writes:
  - data/vocab.json          : char_to_id + id_to_char mappings
  - data/train.npy           : training tokens (uint8 array)
  - data/val.npy             : validation tokens (uint8 array)
  - data/test.npy            : test tokens (uint8 array)
  - data/tokenizer_info.json : metadata about vocab and splits
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np

# ───────── Configuration ─────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_FILE = PROJECT_ROOT / "data" / "corpus.txt"
DATA_DIR = PROJECT_ROOT / "data"

VOCAB_FILE = DATA_DIR / "vocab.json"
TRAIN_FILE = DATA_DIR / "train.npy"
VAL_FILE = DATA_DIR / "val.npy"
TEST_FILE = DATA_DIR / "test.npy"
INFO_FILE = DATA_DIR / "tokenizer_info.json"

TRAIN_FRAC = 0.80
VAL_FRAC = 0.10


# ───────── Vocabulary construction ─────────

def build_vocab(text: str) -> tuple[dict, dict]:
    """Build char-to-ID and ID-to-char mappings from the text."""
    unique_chars = sorted(set(text))
    char_to_id = {c: i for i, c in enumerate(unique_chars)}
    id_to_char = {i: c for c, i in char_to_id.items()}
    return char_to_id, id_to_char


# ───────── Encoding ─────────

def encode(text: str, char_to_id: dict) -> np.ndarray:
    """Convert text to a uint8 NumPy array of token IDs."""
    ids = [char_to_id[c] for c in text]
    return np.array(ids, dtype=np.uint8)


# ───────── Splitting ─────────

def split(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split token array into train/val/test by contiguous chunks."""
    n = len(tokens)
    train_end = int(n * TRAIN_FRAC)
    val_end = int(n * (TRAIN_FRAC + VAL_FRAC))
    return tokens[:train_end], tokens[train_end:val_end], tokens[val_end:]


# ───────── Main ─────────

def setup_logging() -> logging.Logger:
    logger = logging.getLogger("tokenizer")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger


def main():
    logger = setup_logging()
    logger.info("Tokenizer starting")

    if not CORPUS_FILE.exists():
        logger.error(f"Corpus file not found: {CORPUS_FILE}")
        logger.error("Run clean_lyrics.py first.")
        return

    logger.info(f"Loading corpus from {CORPUS_FILE}")
    text = CORPUS_FILE.read_text(encoding="utf-8")
    logger.info(f"  Loaded {len(text):,} characters")

    logger.info("Building vocabulary")
    char_to_id, id_to_char = build_vocab(text)
    vocab_size = len(char_to_id)
    logger.info(f"  Vocab size: {vocab_size}")

    logger.info("Encoding corpus to integer IDs")
    tokens = encode(text, char_to_id)
    logger.info(f"  Encoded array shape: {tokens.shape}, dtype: {tokens.dtype}")
    memory_mb = tokens.nbytes / (1024 * 1024)
    logger.info(f"  In-memory size: {memory_mb:.2f} MB")

    logger.info("Splitting into train/val/test")
    train, val, test = split(tokens)
    logger.info(f"  Train: {len(train):>10,} tokens ({100*len(train)/len(tokens):.1f}%)")
    logger.info(f"  Val:   {len(val):>10,} tokens ({100*len(val)/len(tokens):.1f}%)")
    logger.info(f"  Test:  {len(test):>10,} tokens ({100*len(test)/len(tokens):.1f}%)")

    logger.info(f"Saving vocab to {VOCAB_FILE}")
    vocab_data = {
        "char_to_id": char_to_id,
        "id_to_char": {str(i): c for i, c in id_to_char.items()},
    }
    VOCAB_FILE.write_text(json.dumps(vocab_data, ensure_ascii=True, indent=2))

    logger.info("Saving token arrays")
    np.save(TRAIN_FILE, train)
    np.save(VAL_FILE, val)
    np.save(TEST_FILE, test)
    logger.info(f"  Wrote {TRAIN_FILE.name}, {VAL_FILE.name}, {TEST_FILE.name}")

    info = {
        "vocab_size": vocab_size,
        "total_tokens": len(tokens),
        "train_tokens": len(train),
        "val_tokens": len(val),
        "test_tokens": len(test),
        "dtype": str(tokens.dtype),
        "corpus_file": str(CORPUS_FILE.relative_to(PROJECT_ROOT)),
    }
    INFO_FILE.write_text(json.dumps(info, indent=2))
    logger.info(f"  Wrote {INFO_FILE.name}")

    logger.info("Self-test: decoding first 200 tokens back to text")
    decoded = "".join(id_to_char[int(i)] for i in train[:200])
    logger.info(f"  First 200 chars:\n{decoded}")

    logger.info("Tokenizer done")


if __name__ == "__main__":
    main()