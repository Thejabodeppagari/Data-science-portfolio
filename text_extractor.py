"""
Text Extractor - Scrape financial articles from URLs
Reads URL list from data/input.xlsx, saves .txt files to data/articles/
"""

import time
import requests
import pandas as pd
from pathlib import Path
from bs4 import BeautifulSoup

BASE_DIR     = Path(__file__).parent
INPUT_FILE   = BASE_DIR / "data" / "input.xlsx"
ARTICLES_DIR = BASE_DIR / "data" / "articles"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/112.0.0.0 Safari/537.36"
    )
}


def extract_article_text(url: str) -> str:
    """Fetch URL and extract clean paragraph text."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        # Remove script / style tags
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        paragraphs = soup.find_all("p")
        text = "\n".join(p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True))
        return text
    except Exception as e:
        print(f"    ⚠️  Failed: {url} → {e}")
        return ""


def run_extractor():
    if not INPUT_FILE.exists():
        print(f"⚠️  Input file not found: {INPUT_FILE}")
        print("    Create data/input.xlsx with columns: URL_ID, URL")
        return

    ARTICLES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(INPUT_FILE)
    print(f"Found {len(df)} URLs to process...\n")

    for _, row in df.iterrows():
        url_id = str(row.get("URL_ID", row.name))
        url    = str(row.get("URL", ""))
        if not url:
            continue

        out_path = ARTICLES_DIR / f"{url_id}.txt"
        if out_path.exists():
            print(f"  ⏭  Already extracted: {url_id}")
            continue

        print(f"  ↓  Extracting {url_id}: {url[:60]}...")
        text = extract_article_text(url)
        if text:
            out_path.write_text(text, encoding="utf-8")
            print(f"     ✓ Saved ({len(text)} chars)")
        else:
            print(f"     ✗ Empty content, skipping")

        time.sleep(1)  # polite crawl delay

    print("\n✅ Extraction complete!")


if __name__ == "__main__":
    run_extractor()
