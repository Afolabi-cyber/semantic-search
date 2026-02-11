"""
Wikipedia Semantic Search
--------------------------
Run the script, enter a person's name, scrape Wikipedia,
then ask any question about them in a loop.

Setup:
    pip install requests beautifulsoup4 sentence-transformers chromadb
"""

import re
import sys
import requests
import chromadb
from bs4 import BeautifulSoup
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


# ── Configuration ──────────────────────────────────────────────────────────────
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 50
EMBED_MODEL   = "all-MiniLM-L6-v2"
DB_PATH       = "./chroma_db"
COLLECTION    = "wikipedia_pages"
HEADERS       = {"User-Agent": "WikiSemanticSearch/1.0"}
TOP_K         = 3   # chunks returned per question


# ── Scraper ────────────────────────────────────────────────────────────────────

def scrape_wikipedia(name: str) -> dict | None:
    url      = f"https://en.wikipedia.org/wiki/{name.replace(' ', '_')}"
    response = requests.get(url, headers=HEADERS, timeout=10)

    if response.status_code != 200:
        return None

    soup = BeautifulSoup(response.text, "html.parser")

    # Not a real article (disambiguation or missing)
    if soup.find("div", {"class": "noarticletext"}):
        return None

    title_tag = soup.find("h1", {"id": "firstHeading"})
    title     = title_tag.get_text(strip=True) if title_tag else name

    content_div = soup.find("div", {"id": "mw-content-text"})
    if not content_div:
        return None

    # Remove noise: infoboxes, navboxes, references, captions, edit buttons
    for tag in content_div.find_all(
        ["table", "sup", "span", "div"],
        class_=lambda c: c and any(x in c for x in [
            "infobox", "navbox", "reflist", "mw-editsection",
            "thumb", "hatnote", "toc", "sistersitebox"
        ]),
    ):
        tag.decompose()

    parts = []
    for tag in content_div.find_all(["p", "h2", "h3"]):
        text = tag.get_text(separator=" ", strip=True)
        text = re.sub(r"\[[\d\w]+\]", "", text)   # strip citation markers [1]
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 30:
            parts.append(text)

    full_text = "\n\n".join(parts)
    chunks    = split_into_chunks(full_text, title)

    return {"name": name, "title": title, "url": url, "chunks": chunks}


def split_into_chunks(text: str, title: str) -> list[dict]:
    words  = text.split()
    chunks = []
    start  = 0
    idx    = 0

    while start < len(words):
        end        = min(start + CHUNK_SIZE, len(words))
        chunk_text = " ".join(words[start:end])

        # End at a sentence boundary when possible
        last_period = chunk_text.rfind(".")
        if last_period > len(chunk_text) * 0.6:
            chunk_text = chunk_text[: last_period + 1]

        chunks.append({"text": chunk_text, "chunk_index": idx, "source_title": title})
        idx   += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# ── Vector DB ──────────────────────────────────────────────────────────────────

def get_collection():
    client = chromadb.PersistentClient(
        path=DB_PATH,
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def ingest(data: dict, model: SentenceTransformer, collection) -> None:
    name   = data["name"]
    chunks = data["chunks"]

    # Remove stale data for this person
    existing = collection.get(where={"person_name": name})
    if existing["ids"]:
        collection.delete(where={"person_name": name})

    texts      = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    ids = [f"{name}__chunk_{c['chunk_index']}" for c in chunks]
    metadatas = [
        {
            "person_name":  name,
            "source_title": c["source_title"],
            "url":          data["url"],
            "chunk_index":  c["chunk_index"],
        }
        for c in chunks
    ]

    BATCH = 100
    for i in range(0, len(ids), BATCH):
        collection.add(
            ids        = ids[i : i + BATCH],
            embeddings = embeddings[i : i + BATCH],
            documents  = texts[i : i + BATCH],
            metadatas  = metadatas[i : i + BATCH],
        )


def search(query: str, person_name: str, model: SentenceTransformer, collection) -> list[tuple]:
    query_vec = model.encode([query]).tolist()[0]
    results   = collection.query(
        query_embeddings = [query_vec],
        n_results        = TOP_K,
        where            = {"person_name": person_name},
        include          = ["documents", "distances"],
    )
    docs      = results["documents"][0]
    distances = results["distances"][0]
    return [(doc, round((1 - dist) * 100, 1)) for doc, dist in zip(docs, distances)]


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("\n=============================")
    print("  Wikipedia Semantic Search  ")
    print("=============================\n")

    # Load model once
    print("Loading embedding model...")
    model      = SentenceTransformer(EMBED_MODEL)
    collection = get_collection()
    print("Ready.\n")

    # Ask for a name
    name = input("Who do you want to search about? ").strip()
    if not name:
        print("No name entered. Exiting.")
        sys.exit(0)

    # Scrape & ingest
    print(f"\nScraping Wikipedia for '{name}'...")
    data = scrape_wikipedia(name)

    if not data:
        print(f"\nCould not find a Wikipedia article for '{name}'.")
        print("Tip: use the exact Wikipedia title, e.g. 'Michael Jordan (basketball)'")
        sys.exit(1)

    print(f"Found  : {data['title']}")
    print(f"Chunks : {len(data['chunks'])}")
    print("Embedding and storing...")
    ingest(data, model, collection)
    print(f"\nDone! Ask anything about {data['title']}.")
    print("Type 'exit' to quit.\n")

    # Question loop
    while True:
        question = input("Question: ").strip()

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        results = search(question, name, model, collection)

        print(f"\n--- Results for: '{question}' ---\n")
        for i, (chunk, score) in enumerate(results, 1):
            print(f"[{i}] {score}% match")
            print(f"    {chunk[:500].strip()}{'...' if len(chunk) > 500 else ''}")
            print()


if __name__ == "__main__":
    main()