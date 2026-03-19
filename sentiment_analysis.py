"""
Sentiment Analysis and Readability Metrics
For Financial Texts
Author: Your Name | June 2023
"""

import os
import re
import csv
import string
import pandas as pd
from pathlib import Path

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
BASE_DIR       = Path(__file__).parent
DATA_DIR       = BASE_DIR / "data"
STOP_WORDS_DIR = DATA_DIR / "stop_words"
DICT_DIR       = DATA_DIR / "master_dictionary"
ARTICLES_DIR   = DATA_DIR / "articles"
OUTPUT_FILE    = BASE_DIR / "outputs" / "results.csv"


# ─────────────────────────────────────────
# LOAD RESOURCES
# ─────────────────────────────────────────

def load_stop_words() -> set:
    """Load and merge all stop word files."""
    stop_words = set()
    if STOP_WORDS_DIR.exists():
        for f in STOP_WORDS_DIR.glob("*.txt"):
            with open(f, "r", encoding="latin-1") as fh:
                for line in fh:
                    word = line.split("|")[0].strip().lower()
                    if word:
                        stop_words.add(word)
    return stop_words


def load_master_dictionary() -> tuple[set, set]:
    """Load positive and negative word lists."""
    positive_words, negative_words = set(), set()
    pos_file = DICT_DIR / "positive-words.txt"
    neg_file = DICT_DIR / "negative-words.txt"

    if pos_file.exists():
        with open(pos_file, "r", encoding="latin-1") as f:
            positive_words = {line.strip().lower() for line in f if line.strip()}

    if neg_file.exists():
        with open(neg_file, "r", encoding="latin-1") as f:
            negative_words = {line.strip().lower() for line in f if line.strip()}

    return positive_words, negative_words


# ─────────────────────────────────────────
# TEXT CLEANING
# ─────────────────────────────────────────

def clean_text(text: str, stop_words: set) -> list[str]:
    """Lowercase, remove punctuation, filter stop words."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    return [w for w in tokens if w not in stop_words]


# ─────────────────────────────────────────
# SENTIMENT SCORES
# ─────────────────────────────────────────

def compute_sentiment(tokens: list[str], pos_words: set, neg_words: set) -> dict:
    positive_score = sum(1 for w in tokens if w in pos_words)
    negative_score = sum(1 for w in tokens if w in neg_words)
    # Polarity: range [-1, 1]
    polarity_score = (
        (positive_score - negative_score)
        / ((positive_score + negative_score) + 0.000001)
    )
    # Subjectivity: range [0, 1]
    subjectivity_score = (
        (positive_score + negative_score)
        / (len(tokens) + 0.000001)
    )
    return {
        "positive_score":    positive_score,
        "negative_score":    negative_score,
        "polarity_score":    round(polarity_score, 4),
        "subjectivity_score": round(subjectivity_score, 4),
    }


# ─────────────────────────────────────────
# READABILITY METRICS
# ─────────────────────────────────────────

def count_syllables(word: str) -> int:
    """Count syllables using vowel-group heuristic."""
    word = word.lower().rstrip("es").rstrip("ed")
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    return max(1, count)


def is_complex(word: str) -> bool:
    """Complex = more than 2 syllables."""
    return count_syllables(word) > 2


def count_personal_pronouns(text: str) -> int:
    pronouns = re.findall(
        r'\b(I|we|my|ours|us)\b', text, re.IGNORECASE
    )
    # Exclude 'US' (country abbreviation) written in caps
    return sum(1 for p in pronouns if p != "US")


def compute_readability(text: str, tokens: list[str]) -> dict:
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    num_sentences = max(len(sentences), 1)

    all_words_raw = re.findall(r'\b[a-zA-Z]+\b', text)
    word_count = len(tokens)

    avg_sentence_length = round(len(all_words_raw) / num_sentences, 4)

    complex_words     = [w for w in tokens if is_complex(w)]
    complex_word_count = len(complex_words)
    pct_complex        = round(complex_word_count / (word_count + 0.000001), 4)

    fog_index = round(0.4 * (avg_sentence_length + pct_complex * 100), 4)

    avg_words_per_sentence = round(word_count / num_sentences, 4)

    syllable_count = sum(count_syllables(w) for w in tokens)

    personal_pronoun_count = count_personal_pronouns(text)

    avg_word_length = round(
        sum(len(w) for w in tokens) / (word_count + 0.000001), 4
    )

    return {
        "avg_sentence_length":      avg_sentence_length,
        "pct_complex_words":        pct_complex,
        "fog_index":                fog_index,
        "avg_words_per_sentence":   avg_words_per_sentence,
        "complex_word_count":       complex_word_count,
        "word_count":               word_count,
        "syllable_count_per_word":  round(syllable_count / (word_count + 0.000001), 4),
        "personal_pronouns":        personal_pronoun_count,
        "avg_word_length":          avg_word_length,
    }


# ─────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────

def analyze_article(filepath: Path, stop_words: set, pos_words: set, neg_words: set) -> dict:
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    tokens = clean_text(text, stop_words)
    sentiment = compute_sentiment(tokens, pos_words, neg_words)
    readability = compute_readability(text, tokens)

    return {"filename": filepath.name, **sentiment, **readability}


def run_pipeline():
    print("Loading resources...")
    stop_words = load_stop_words()
    pos_words, neg_words = load_master_dictionary()
    print(f"  Stop words: {len(stop_words)}")
    print(f"  Positive words: {len(pos_words)}")
    print(f"  Negative words: {len(neg_words)}")

    article_files = list(ARTICLES_DIR.glob("*.txt"))
    if not article_files:
        print(f"\n⚠️  No .txt files found in {ARTICLES_DIR}")
        print("    Please add article text files and re-run.")
        return

    print(f"\nAnalysing {len(article_files)} article(s)...")
    results = []
    for fp in sorted(article_files):
        row = analyze_article(fp, stop_words, pos_words, neg_words)
        results.append(row)
        print(f"  ✓ {fp.name}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅ Results saved to: {OUTPUT_FILE}")
    print(df.head())


if __name__ == "__main__":
    run_pipeline()
