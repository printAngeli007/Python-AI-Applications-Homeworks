import csv
import json
import os
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import requests
import nltk
from dotenv import load_dotenv
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from textblob import TextBlob

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "results"
API_URL = "https://www.googleapis.com/youtube/v3/commentThreads"


def get_video_id(value: str) -> str:
    """Accept a YouTube video ID or a regular YouTube URL."""
    value = value.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value

    parsed = urlparse(value)
    if parsed.hostname in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/")[0]
    elif parsed.hostname and parsed.hostname.endswith("youtube.com"):
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        else:
            parts = parsed.path.strip("/").split("/")
            video_id = parts[1] if len(parts) > 1 and parts[0] in {"embed", "shorts", "live"} else ""
    else:
        video_id = ""

    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Please enter a valid YouTube video URL or 11-character video ID.")
    return video_id


def export_youtube_comments(video_id: str, api_key: str, max_comments: int = 500):
    """Export public top-level comments using YouTube Data API v3."""
    comments = []
    page_token = None

    while len(comments) < max_comments:
        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": min(100, max_comments - len(comments)),
            "textFormat": "plainText",
            "key": api_key,
            "order": "time",
        }
        if page_token:
            params["pageToken"] = page_token

        response = requests.get(API_URL, params=params, timeout=30)
        if response.status_code != 200:
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except Exception:
                detail = response.text
            raise RuntimeError(f"YouTube API error ({response.status_code}): {detail}")

        data = response.json()
        for item in data.get("items", []):
            snippet = item.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
            text = snippet.get("textDisplay", "").strip()
            if text:
                comments.append({
                    "comment_id": item.get("snippet", {}).get("topLevelComment", {}).get("id", ""),
                    "author": snippet.get("authorDisplayName", ""),
                    "published_at": snippet.get("publishedAt", ""),
                    "text": text,
                    "like_count": snippet.get("likeCount", 0),
                })

        page_token = data.get("nextPageToken")
        if not page_token or not data.get("items"):
            break

    return comments


def prepare_nltk():
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for resource_path, package in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package, quiet=True)


def process_comment(text: str, english_stop_words, stemmer, lemmatizer):
    tokens = [token.lower() for token in word_tokenize(text) if re.search(r"[A-Za-z]", token)]
    filtered = [token for token in tokens if token not in english_stop_words]
    stems = [stemmer.stem(token) for token in filtered]
    lemmas = [lemmatizer.lemmatize(token) for token in filtered]

    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.1:
        sentiment = "positive"
    elif polarity < -0.1:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    return {
        "tokens": tokens,
        "tokens_without_stopwords": filtered,
        "stems": stems,
        "lemmas": lemmas,
        "sentiment_polarity": round(polarity, 4),
        "sentiment": sentiment,
    }


def save_results(records):
    OUTPUT_DIR.mkdir(exist_ok=True)
    json_path = OUTPUT_DIR / "processed_reviews.json"
    csv_path = OUTPUT_DIR / "processed_reviews.csv"
    summary_path = OUTPUT_DIR / "sentiment_summary.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)

    fields = [
        "comment_id", "author", "published_at", "text", "like_count",
        "tokens", "tokens_without_stopwords", "stems", "lemmas",
        "sentiment_polarity", "sentiment",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = record.copy()
            for field in ("tokens", "tokens_without_stopwords", "stems", "lemmas"):
                row[field] = " ".join(row[field])
            writer.writerow(row)

    counts = Counter(record["sentiment"] for record in records)
    summary = {
        "total_comments": len(records),
        "positive": counts.get("positive", 0),
        "neutral": counts.get("neutral", 0),
        "negative": counts.get("negative", 0),
    }
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return json_path, csv_path, summary_path, summary


def main():
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("YOUTUBE_API_KEY", "").strip()
    if not api_key:
        print("Missing YOUTUBE_API_KEY. Copy .env.example to .env and add your API key.")
        return

    video_url = input("Enter YouTube video URL or video ID: ").strip()
    try:
        video_id = get_video_id(video_url)
    except ValueError as error:
        print(error)
        return

    limit_text = input("Maximum comments to export (default 500): ").strip()
    max_comments = int(limit_text) if limit_text.isdigit() and int(limit_text) > 0 else 500

    print("Exporting YouTube comments...")
    try:
        comments = export_youtube_comments(video_id, api_key, max_comments)
    except Exception as error:
        print(f"Could not export comments: {error}")
        return

    if not comments:
        print("No public comments were found for this video.")
        return

    print("Preparing NLP tools...")
    prepare_nltk()
    english_stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    print(f"Processing {len(comments)} comments...")
    records = []
    for comment in comments:
        processed = process_comment(comment["text"], english_stop_words, stemmer, lemmatizer)
        records.append({**comment, **processed})

    json_path, csv_path, summary_path, summary = save_results(records)
    print("\nSentiment summary:")
    print(f"Total: {summary['total_comments']}")
    print(f"Positive: {summary['positive']}")
    print(f"Neutral:  {summary['neutral']}")
    print(f"Negative: {summary['negative']}")
    print("\nFiles saved:")
    print(json_path)
    print(csv_path)
    print(summary_path)


if __name__ == "__main__":
    main()
