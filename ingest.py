"""
ingest.py — Run ONCE to download PDFs and build the ChromaDB index.
Uses Google's text-embedding-004 model (free) for embeddings.

Usage:
    GEMINI_API_KEY=your_key python ingest.py
"""

import os
import re
import time
import pathlib
import pdfplumber
import chromadb
import httpx
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
genai.configure(api_key=GEMINI_API_KEY)

CHROMA_DIR = "./chroma_db"
PDF_DIR = pathlib.Path("pdfs")

# ── The 4 required documents ──────────────────────────────────────────────────
DOCS = {
    "APPLE_2022_10K":     "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/APPLE_2022_10K.pdf",
    "MICROSOFT_2023_10K": "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/MICROSOFT_2023_10K.pdf",
    "AMAZON_2022_10K":    "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/AMAZON_2022_10K.pdf",
    "NETFLIX_2022_10K":   "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/NETFLIX_2022_10K.pdf",
}

# Friendly names for citations
COMPANY_NAMES = {
    "APPLE":     "Apple Inc.",
    "MICROSOFT": "Microsoft Corporation",
    "AMAZON":    "Amazon.com, Inc.",
    "NETFLIX":   "Netflix, Inc.",
}

DOC_TITLES = {
    "APPLE_2022_10K":     "Apple 10-K FY2022",
    "MICROSOFT_2023_10K": "Microsoft 10-K FY2023",
    "AMAZON_2022_10K":    "Amazon 10-K FY2022",
    "NETFLIX_2022_10K":   "Netflix 10-K FY2022",
}


def download_pdfs():
    PDF_DIR.mkdir(exist_ok=True)
    for name, url in DOCS.items():
        dest = PDF_DIR / f"{name}.pdf"
        if not dest.exists():
            print(f"  Downloading {name}...")
            with httpx.Client(timeout=120, follow_redirects=True) as client:
                r = client.get(url)
                r.raise_for_status()
                dest.write_bytes(r.content)
            print(f"  [OK] {name} ({dest.stat().st_size // 1024} KB)")
        else:
            print(f"  [OK] {name} already exists")


def extract_section_hint(text: str) -> str:
    """Try to infer the section name from text headers."""
    headers = [
        "Management's Discussion", "MD&A", "Risk Factors",
        "Financial Statements", "Consolidated Statements",
        "Notes to Financial", "Selected Financial",
        "Business Overview", "Segment", "Revenue",
        "Operations", "Liquidity", "Item ",
        "Balance Sheet", "Cash Flow", "Stockholders",
        "Income Statement", "Comprehensive Income",
    ]
    for h in headers:
        if h.lower() in text[:500].lower():
            return h
    return "Annual Report"


def extract_year_from_key(doc_key: str) -> str:
    """Extract fiscal year from document key like APPLE_2022_10K -> 2022."""
    match = re.search(r"(\d{4})", doc_key)
    return match.group(1) if match else "Unknown"


def table_to_markdown(table) -> str:
    """Convert pdfplumber table to clean Markdown."""
    if not table:
        return ""
    rows = []
    for i, row in enumerate(table):
        cells = [str(c or "").strip().replace("\n", " ") for c in row]
        rows.append("| " + " | ".join(cells) + " |")
        if i == 0:
            rows.append("| " + " | ".join(["---"] * len(cells)) + " |")
    return "\n".join(rows)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using Gemini gemini-embedding-001, with robust retry."""
    all_embeddings = []
    for attempt in range(5):
        try:
            result = genai.embed_content(
                model="models/gemini-embedding-001",
                content=texts,
                task_type="RETRIEVAL_DOCUMENT",
            )
            all_embeddings = result["embedding"]
            break
        except Exception as e:
            err_str = str(e).lower()
            if attempt == 4:
                raise
            # Longer wait for rate-limit / quota errors
            if "429" in str(e) or "resource" in err_str or "quota" in err_str or "exhausted" in err_str:
                wait = 60 * (attempt + 1)  # 60s, 120s, 180s, 240s
                print(f"    Rate limited! Waiting {wait}s before retry {attempt+1}...")
            else:
                wait = 5 * (attempt + 1)
                print(f"    Embed retry {attempt+1}: {e} -- waiting {wait}s")
            time.sleep(wait)
    return all_embeddings


def ingest():
    print("\n=== Financial RAG — Ingestion ===\n")

    print("Step 1: Downloading PDFs...")
    download_pdfs()

    print("\nStep 2: Setting up ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    # Fresh collection
    try:
        client.delete_collection("financebench")
    except Exception:
        pass
    collection = client.get_or_create_collection(
        "financebench",
        metadata={"hnsw:space": "cosine"},
    )

    print("\nStep 3: Parsing PDFs and building chunks...")
    all_texts, all_metadatas, all_ids = [], [], []
    chunk_id = 0

    for doc_key, _ in DOCS.items():
        pdf_path = PDF_DIR / f"{doc_key}.pdf"
        parts = doc_key.split("_")
        company_code = parts[0]
        company_name = COMPANY_NAMES.get(company_code, company_code)
        doc_title = DOC_TITLES.get(doc_key, doc_key)
        fiscal_year = extract_year_from_key(doc_key)

        print(f"  Parsing {doc_key}...")
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, start=1):
                # ── Body text ──────────────────────────────────────────────
                body_text = page.extract_text() or ""

                # ── Tables → Markdown ───────────────────────────────────────
                table_texts = []
                try:
                    tables = page.extract_tables()
                    for table in tables:
                        md = table_to_markdown(table)
                        if md and len(md) > 50:
                            table_texts.append(md)
                except Exception:
                    pass

                # ── Combine and clean ───────────────────────────────────────
                full_text = body_text
                for t in table_texts:
                    full_text += "\n\n[TABLE]\n" + t

                full_text = full_text.strip()
                if not full_text or len(full_text) < 40:
                    continue

                # Truncate to ~2500 chars to keep embeddings meaningful
                chunk_text = full_text[:2500]
                section_hint = extract_section_hint(body_text)

                all_texts.append(chunk_text)
                all_metadatas.append({
                    "company": company_code,
                    "company_name": company_name,
                    "document": doc_key,
                    "doc_title": doc_title,
                    "page": page_num,
                    "total_pages": total_pages,
                    "section": section_hint,
                    "has_table": len(table_texts) > 0,
                    "year": fiscal_year,
                })
                all_ids.append(f"{doc_key}_p{page_num}")
                chunk_id += 1

                # If page had tables, also add a table-only chunk for better retrieval
                if table_texts:
                    table_combined = "\n\n".join(table_texts)[:2500]
                    all_texts.append(f"[FINANCIAL TABLE - {company_name}, page {page_num}]\n{table_combined}")
                    all_metadatas.append({
                        "company": company_code,
                        "company_name": company_name,
                        "document": doc_key,
                        "doc_title": doc_title,
                        "page": page_num,
                        "total_pages": total_pages,
                        "section": section_hint + " (Table)",
                        "has_table": True,
                        "year": fiscal_year,
                    })
                    all_ids.append(f"{doc_key}_p{page_num}_table")
                    chunk_id += 1

        print(f"    -> {doc_key}: extracted chunks up to page {total_pages}")

    print(f"\n  Total chunks to embed: {len(all_texts)}")

    print("\nStep 4: Embedding with Gemini gemini-embedding-001...")
    BATCH = 10  # small batches to stay within free-tier rate limits
    all_embeddings = []
    for i in range(0, len(all_texts), BATCH):
        batch_texts = all_texts[i : i + BATCH]
        embs = embed_texts(batch_texts)
        all_embeddings.extend(embs)
        done = min(i + BATCH, len(all_texts))
        print(f"  Embedded {done}/{len(all_texts)} chunks...")
        time.sleep(2)  # 2s between batches to respect free-tier rate limits

    print("\nStep 5: Storing in ChromaDB...")
    UPSERT_BATCH = 100
    for i in range(0, len(all_texts), UPSERT_BATCH):
        collection.upsert(
            ids=all_ids[i : i + UPSERT_BATCH],
            documents=all_texts[i : i + UPSERT_BATCH],
            metadatas=all_metadatas[i : i + UPSERT_BATCH],
            embeddings=all_embeddings[i : i + UPSERT_BATCH],
        )

    print(f"\n[DONE] Ingestion complete! {collection.count()} chunks stored in ChromaDB.")
    print(f"   Path: {CHROMA_DIR}/")


if __name__ == "__main__":
    ingest()
