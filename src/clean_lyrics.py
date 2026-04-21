"""
Clean scraped lyrics from data/raw/ into usable training data.

Produces:
  - data/cleaned/<artist>.txt : one file per artist, cleaned & concatenated
  - data/corpus.txt            : all songs combined, with song separators

Idempotent: safe to re-run. Overwrites outputs each time.
"""

import logging
import re
import sys
import unicodedata
from pathlib import Path

# ───────── Configuration ─────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
CORPUS_FILE = PROJECT_ROOT / "data" / "corpus.txt"

MIN_SONG_LENGTH = 200
DUPLICATE_THRESHOLD = 0.85
SONG_SEPARATOR = "\n<|endofsong|>\n"


# ───────── Cyrillic lookalike mapping ─────────

CYRILLIC_TO_ASCII = {
    'а': 'a', 'в': 'b', 'е': 'e', 'ѕ': 's', 'і': 'i',
    'ј': 'j', 'о': 'o', 'р': 'p', 'с': 'c', 'у': 'y', 'х': 'x',
    'А': 'A', 'В': 'B', 'Е': 'E', 'К': 'K', 'М': 'M',
    'Н': 'H', 'О': 'O', 'Р': 'P', 'С': 'C', 'Т': 'T',
    'Х': 'X', 'У': 'Y',
}


def fix_cyrillic_lookalikes(text: str) -> str:
    """Replace Cyrillic characters used as Latin lookalikes with ASCII equivalents."""
    return "".join(CYRILLIC_TO_ASCII.get(c, c) for c in text)


# ───────── Unicode normalization ─────────

def normalize_unicode(text: str) -> str:
    """NFKC normalize, map punctuation variants, drop remaining non-ASCII."""
    text = unicodedata.normalize("NFKC", text)

    replacements = {
        '"': '"', '"': '"',
        ''': "'", ''': "'",
        '–': '-', '—': '-',
        '…': '...',
        '\u200b': '',
        '\u00a0': ' ',
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    text = text.encode("ascii", errors="ignore").decode("ascii")
    return text


# ───────── Junk stripping ─────────

def strip_genius_junk(text: str) -> str:
    """Remove Genius page template scraps from start and end."""
    text = re.sub(r"^\s*\d+\s*Contributors.*?\n", "", text, count=1, flags=re.DOTALL)
    text = re.sub(r"^\s*Translations.*?\n\n", "", text, count=1, flags=re.DOTALL)
    text = re.sub(r"^[^\[]*Lyrics\s*\n", "", text, count=1)
    text = re.sub(r"\d+\s*Embed\s*$", "", text, flags=re.DOTALL)
    text = re.sub(r"You might also like.*$", "", text, flags=re.DOTALL)
    text = re.sub(r"See [A-Z].*Live.*Get tickets.*$", "", text, flags=re.DOTALL)
    return text.strip()


# ───────── Section header normalization ─────────

def normalize_section_headers(text: str) -> str:
    """Strip artist attributions from [Label: Artist] headers."""
    text = re.sub(r"\[([^\]:—-]+?)\s*[:—-][^\]]*\]", r"[\1]", text)
    text = re.sub(r"\[ +", "[", text)
    text = re.sub(r" +\]", "]", text)
    return text


# ───────── Whitespace / case normalization ─────────

def lowercase_and_whitespace(text: str) -> str:
    """Lowercase, strip line ends, collapse whitespace."""
    text = text.lower()
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# ───────── Per-song pipeline ─────────

def clean_song(raw_text: str) -> str:
    """Apply the full cleaning pipeline to a single song."""
    text = fix_cyrillic_lookalikes(raw_text)
    text = normalize_unicode(text)
    text = strip_genius_junk(text)
    text = normalize_section_headers(text)
    text = lowercase_and_whitespace(text)
    return text

# ───────── Rare character stripping ─────────

RARE_CHAR_THRESHOLD = 5  # chars appearing < this many times are stripped


def find_rare_chars(songs: list[tuple[str, str, str]],
                    threshold: int) -> set[str]:
    """
    Identify characters that appear fewer than `threshold` times across
    all songs. Returns the set of chars to strip.
    Newlines, spaces, tabs are never considered rare.
    """
    from collections import Counter
    counts: Counter[str] = Counter()
    for _, _, text in songs:
        counts.update(text)

    # Never strip whitespace chars, digits, letters, or the separator chars
    protected = set(" \n\t") | set("abcdefghijklmnopqrstuvwxyz0123456789")

    return {c for c, n in counts.items() if n < threshold and c not in protected}


def strip_rare_chars(text: str, rare_chars: set[str]) -> str:
    """Replace rare characters with spaces, then collapse resulting whitespace."""
    if not rare_chars:
        return text
    # Replace each rare char with a space
    translation = str.maketrans({c: " " for c in rare_chars})
    text = text.translate(translation)
    # Collapse any doubled spaces created by the replacement
    text = re.sub(r" {2,}", " ", text)
    # Also handle lines that became whitespace-only
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text

# ───────── Deduplication ─────────

def compute_shingles(s: str, size: int = 5) -> frozenset:
    """Return set of overlapping character n-grams as a frozenset."""
    if len(s) < size:
        return frozenset()
    return frozenset(s[i:i+size] for i in range(len(s) - size + 1))


def deduplicate(songs: list[tuple[str, str, str]],
                logger: logging.Logger) -> list[tuple[str, str, str]]:
    """
    Remove near-duplicate songs; keep first occurrence of each group.

    Optimizations:
      - Shingles computed once per song, cached.
      - Songs sorted by length; only compare pairs within ±15% length.
    """
    # Precompute shingles for all songs once
    logger.info(f"  Precomputing shingles for {len(songs)} songs...")
    indexed = [
        (i, artist, title, text, compute_shingles(text))
        for i, (artist, title, text) in enumerate(songs)
    ]

    # Sort by length — lets us use a sliding-window length filter
    indexed.sort(key=lambda x: len(x[3]))

    logger.info(f"  Comparing (length-filtered)...")
    kept_indices = set()
    duplicates_found = 0

    # We walk the length-sorted list and for each song compare only against
    # songs already kept whose length is within the acceptable ratio.
    kept_items = []  # list of (length, shingles, original_index)
    for i, artist, title, text, shingles in indexed:
        text_len = len(text)
        min_len = text_len * DUPLICATE_THRESHOLD
        max_len = text_len / DUPLICATE_THRESHOLD

        is_dup = False
        for kept_len, kept_shingles, _ in kept_items:
            if kept_len < min_len:
                continue  # too short, skip
            if kept_len > max_len:
                break  # kept_items is sorted by length; rest are too long
            if not shingles or not kept_shingles:
                continue
            # Jaccard
            inter = len(shingles & kept_shingles)
            if inter == 0:
                continue
            union = len(shingles | kept_shingles)
            if inter / union >= DUPLICATE_THRESHOLD:
                is_dup = True
                duplicates_found += 1
                break

        if not is_dup:
            kept_items.append((text_len, shingles, i))
            kept_indices.add(i)

    logger.info(f"  Found {duplicates_found} duplicates")

    # Return in original order (not length-sorted)
    return [songs[i] for i in sorted(kept_indices)]


# ───────── Main ─────────

def setup_logging() -> logging.Logger:
    logger = logging.getLogger("cleaner")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger


def main():
    logger = setup_logging()
    logger.info("Cleaner starting")

    if not RAW_DIR.exists():
        logger.error(f"Raw data directory not found: {RAW_DIR}")
        return

    CLEANED_DIR.mkdir(parents=True, exist_ok=True)

    # Phase 1: clean each song
    logger.info("Phase 1: cleaning individual songs")
    all_songs: list[tuple[str, str, str]] = []
    stats = {"total": 0, "kept": 0, "too_short": 0, "read_errors": 0}

    for artist_dir in sorted(RAW_DIR.iterdir()):
        if not artist_dir.is_dir():
            continue
        artist = artist_dir.name
        artist_kept = 0

        for song_file in sorted(artist_dir.iterdir()):
            if not song_file.is_file() or song_file.suffix != ".txt":
                continue
            stats["total"] += 1

            try:
                raw = song_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as e:
                logger.warning(f"Read error {song_file}: {e}")
                stats["read_errors"] += 1
                continue

            cleaned = clean_song(raw)

            if len(cleaned) < MIN_SONG_LENGTH:
                stats["too_short"] += 1
                continue

            all_songs.append((artist, song_file.stem, cleaned))
            artist_kept += 1
            stats["kept"] += 1

        logger.info(f"  {artist}: {artist_kept} songs kept")

    logger.info(f"Phase 1 done: {stats['kept']}/{stats['total']} songs, "
                f"{stats['too_short']} too short, {stats['read_errors']} read errors")

    logger.info("Phase 1.5: identifying and stripping rare characters")
    rare = find_rare_chars(all_songs, RARE_CHAR_THRESHOLD)
    if rare:
        logger.info(f"  Stripping {len(rare)} rare chars "
                    f"(appearing < {RARE_CHAR_THRESHOLD} times): "
                    f"{sorted(repr(c) for c in rare)}")
        all_songs = [
            (artist, title, strip_rare_chars(text, rare))
            for artist, title, text in all_songs
        ]
    else:
        logger.info("  No rare characters to strip")
    
    # Phase 2: dedup
    logger.info("Phase 2: deduplicating near-identical songs")
    before_dedup = len(all_songs)
    all_songs = deduplicate(all_songs, logger)
    after_dedup = len(all_songs)
    logger.info(f"Phase 2 done: removed {before_dedup - after_dedup} duplicates, "
                f"{after_dedup} unique songs remain")

    # Phase 3: per-artist files
    logger.info("Phase 3: writing per-artist cleaned files")
    per_artist: dict[str, list[str]] = {}
    for artist, _title, text in all_songs:
        per_artist.setdefault(artist, []).append(text)

    for artist, songs in per_artist.items():
        out_path = CLEANED_DIR / f"{artist}.txt"
        out_path.write_text(SONG_SEPARATOR.join(songs), encoding="utf-8")

    logger.info(f"  Wrote {len(per_artist)} artist files to {CLEANED_DIR}")

    # Phase 4: combined corpus
    logger.info("Phase 4: writing combined corpus")
    corpus_text = SONG_SEPARATOR.join(text for _a, _t, text in all_songs)
    CORPUS_FILE.write_text(corpus_text, encoding="utf-8")

    size_mb = CORPUS_FILE.stat().st_size / (1024 * 1024)
    logger.info(f"Wrote corpus: {CORPUS_FILE} ({size_mb:.2f} MB)")
    logger.info(f"Total characters: {len(corpus_text):,}")

    unique_chars = sorted(set(corpus_text))
    logger.info(f"Unique characters in corpus: {len(unique_chars)}")
    logger.info(f"First 50 chars of vocab: {repr(''.join(unique_chars[:50]))}")


if __name__ == "__main__":
    main()