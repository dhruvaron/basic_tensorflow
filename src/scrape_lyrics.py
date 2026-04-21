"""
Scrape country music lyrics from Genius API.

Produces one text file per song under data/raw/<artist_slug>/<song_slug>.txt.
Can be safely re-run — already-downloaded songs are skipped.
"""

import os
import re
import time
import logging
from pathlib import Path

from dotenv import load_dotenv
from lyricsgenius import Genius

# ───────── Configuration ─────────

ARTISTS = [
    # Core modern mainstream
    "Morgan Wallen",
    "Luke Combs",
    "Chris Stapleton",
    "Zach Bryan",
    "Kane Brown",
    "Thomas Rhett",
    "Dan + Shay",
    "Jason Aldean",
    "Florida Georgia Line",
    "Sam Hunt",
    # Established modern stars
    "Miranda Lambert",
    "Carrie Underwood",
    "Keith Urban",
    "Blake Shelton",
    "Luke Bryan",
    "Tim McGraw",
    "Kenny Chesney",
    "Brett Young",
    "Old Dominion",
    # Modern/Americana edge
    "Tyler Childers",
    "Cody Johnson",
    "HARDY",
    "Parker McCollum",
    "Jelly Roll",
    # Early-career country
    "Taylor Swift",
]

MAX_SONGS_PER_ARTIST = 150 #small change for now
SLEEP_BETWEEN_REQUESTS = 1.0
REQUEST_TIMEOUT = 15

EXCLUDED_TERMS = ["(Remix)", "(Live)", "(Demo)", "(Acoustic)", "(Edit)"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
LOG_FILE = PROJECT_ROOT / "data" / "scraping_log.txt"


# ───────── Logging ─────────

def setup_logging():
    """Configure logging to both console and file."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("scraper")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s",
                          datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(file_handler)

    import sys
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(console_handler)

    return logger


# ───────── Helpers ─────────

def slugify(name: str) -> str:
    """Convert a string into a filesystem-safe slug."""
    s = name.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = s.strip("_")
    return s or "unknown"


def song_filepath(artist_name: str, song_title: str) -> Path:
    """Return the full path where a song should be saved."""
    return RAW_DATA_DIR / slugify(artist_name) / f"{slugify(song_title)}.txt"


def is_already_downloaded(artist_name: str, song_title: str) -> bool:
    """Check if we've already saved this song."""
    return song_filepath(artist_name, song_title).exists()


def save_lyrics(artist_name: str, song_title: str, lyrics: str) -> Path:
    """Write lyrics to disk. Returns the path written to."""
    path = song_filepath(artist_name, song_title)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(lyrics, encoding="utf-8")
    return path


# ───────── Genius client ─────────

def make_genius_client(token: str) -> Genius:
    """Instantiate a configured Genius client."""
    client = Genius(
        access_token=token,
        timeout=REQUEST_TIMEOUT,
        sleep_time=SLEEP_BETWEEN_REQUESTS,
        retries=1,                      # was 3 — don't retry forever on bad songs
        remove_section_headers=False,
        skip_non_songs=True,
        excluded_terms=EXCLUDED_TERMS,
        verbose=False,
    )
    # Give the underlying HTTP session a browser-like User-Agent
    # to reduce the chance Genius blocks lyric page scrapes.
    client._session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    })
    return client


# ───────── Scraping ─────────

def scrape_artist(genius: Genius, artist_name: str, logger: logging.Logger) -> dict:
    """..."""
    logger.info(f"=== Starting: {artist_name} ===")
    stats = {"artist": artist_name, "attempted": 0, "saved": 0,
             "skipped_existing": 0, "failed": 0}

    # Step 1: find the artist's Genius ID via search (no lyric scraping)
    logger.info(f"  Looking up artist on Genius...")
    try:
        search_response = genius.search_artists(artist_name, per_page=5)
    except Exception as e:
        logger.error(f"Failed to search for '{artist_name}': {e}")
        stats["failed"] = -1
        return stats

    artist_id = None
    for section in search_response.get("sections", []):
        for hit in section.get("hits", []):
            result = hit.get("result", {})
            if result.get("name", "").lower() == artist_name.lower():
                artist_id = result.get("id")
                break
        if artist_id is not None:
            break

    if artist_id is None:
        logger.error(f"Could not find artist '{artist_name}' on Genius")
        stats["failed"] = -1
        return stats

    logger.info(f"  Found artist ID {artist_id}, paginating song list...")

    # Step 2: paginate through song metadata (API only, no lyric scraping)
    song_metadata = []
    page = 1
    per_page = 50
    while len(song_metadata) < MAX_SONGS_PER_ARTIST:
        try:
            response = genius.artist_songs(
                artist_id,
                sort="popularity",
                per_page=per_page,
                page=page,
            )
        except Exception as e:
            logger.error(f"  Failed to fetch song page {page}: {e}")
            break

        songs_on_page = response.get("songs", [])
        if not songs_on_page:
            break  # no more songs

        song_metadata.extend(songs_on_page)

        if response.get("next_page") is None:
            break
        page += 1

    song_metadata = song_metadata[:MAX_SONGS_PER_ARTIST]
    logger.info(f"  Found {len(song_metadata)} songs to process")

    # Step 3: for each song, skip if we have it, otherwise fetch lyrics
    for song_meta in song_metadata:
        stats["attempted"] += 1
        title = song_meta.get("title", "untitled")

        # Filter out features and remixes at this layer too (belt-and-suspenders)
        primary_artist = song_meta.get("primary_artist", {}).get("name", "")
        if primary_artist.lower() != artist_name.lower():
            # This song's primary artist is someone else — it's a feature
            continue
        if any(term.lower() in title.lower() for term in EXCLUDED_TERMS):
            continue

        # Fast path: already on disk, no network call at all
        if is_already_downloaded(artist_name, title):
            stats["skipped_existing"] += 1
            continue

        # Actually fetch the lyrics for this one song
        try:
            lyrics = genius.lyrics(song_url=song_meta.get("url"))
        except Exception as e:
            logger.warning(f"  Failed to fetch lyrics for '{title}': {e}")
            stats["failed"] += 1
            continue

        if not lyrics or len(lyrics.strip()) < 100:
            logger.warning(f"  Too short, skipping: {title}")
            stats["failed"] += 1
            continue

        try:
            save_lyrics(artist_name, title, lyrics)
            stats["saved"] += 1
            logger.info(f"  Saved: {title}")
        except OSError as e:
            logger.error(f"  Failed to write '{title}': {e}")
            stats["failed"] += 1

    logger.info(
        f"=== Done: {artist_name} "
        f"({stats['saved']} saved, {stats['skipped_existing']} skipped, "
        f"{stats['failed']} failed) ==="
    )
    return stats


# ───────── Main ─────────

def main():
    logger = setup_logging()
    logger.info("Scrape starting")

    load_dotenv()
    token = os.environ.get("GENIUS_ACCESS_TOKEN")
    if not token:
        logger.error("GENIUS_ACCESS_TOKEN not found. Is .env set up correctly?")
        return

    genius = make_genius_client(token)

    all_stats = []
    for i, artist_name in enumerate(ARTISTS, start=1):
        logger.info(f"[{i}/{len(ARTISTS)}] {artist_name}")
        try:
            stats = scrape_artist(genius, artist_name, logger)
        except KeyboardInterrupt:
            logger.warning("Interrupted by user. Exiting.")
            break
        except Exception as e:
            logger.error(f"Unexpected error on {artist_name}: {e}")
            stats = {"artist": artist_name, "failed": -1}
        all_stats.append(stats)

    logger.info("========== Summary ==========")
    total_saved = sum(s.get("saved", 0) for s in all_stats)
    total_skipped = sum(s.get("skipped_existing", 0) for s in all_stats)
    logger.info(f"Total songs saved this run: {total_saved}")
    logger.info(f"Total songs skipped (already had): {total_skipped}")
    logger.info(f"Artists processed: {len(all_stats)}/{len(ARTISTS)}")

    failures = [s["artist"] for s in all_stats if s.get("failed", 0) < 0]
    if failures:
        logger.warning(f"Artist-level failures: {failures}")


if __name__ == "__main__":
    main()