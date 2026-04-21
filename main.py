"""
main.py — FastAPI server for the Financial Research RAG Challenge.
Uses Gemini 1.5 Flash (LLM) + Gemini text-embedding-004 (embeddings) + ChromaDB.
All free via Google AI Studio.
"""

import os
import re
import time
import chromadb
import google.generativeai as genai
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
genai.configure(api_key=GEMINI_API_KEY)

CHROMA_DIR = "./chroma_db"

ALL_COMPANIES = ["APPLE", "MICROSOFT", "AMAZON", "NETFLIX"]

COMPANY_ALIASES = {
    "apple": "APPLE", "aapl": "APPLE",
    "microsoft": "MICROSOFT", "msft": "MICROSOFT",
    "amazon": "AMAZON", "amzn": "AMAZON", "aws": "AMAZON",
    "netflix": "NETFLIX", "nflx": "NETFLIX",
}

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

SYSTEM_PROMPT = """You are a precise financial research assistant. Answer questions using ONLY the provided context excerpts from SEC 10-K annual reports.

STRICT RULES:
1. Base your answer SOLELY on the provided context. Do not use outside knowledge.
2. For any number or statistic, cite exactly which document and page it came from.
3. If a question requires arithmetic (e.g., growth rate, margin calculation), show each step:
   - State the two values you are using and where they come from
   - Show the formula: e.g., Growth Rate = (New - Old) / Old × 100
   - Show the calculation with actual numbers
   - State the final result
4. If the question has multiple parts, address EVERY part separately.
5. For cross-company comparisons, present data for EVERY company found in the context, then state which is highest/lowest.
6. If the answer is not in the context, say: "The provided documents do not contain enough information to answer this question."
7. Always quote exact dollar figures or percentages from the source.
8. When listing risk factors or multiple items, use numbered bullet points.
9. For segment breakdowns, list each segment with its revenue and percentage of total.
"""

# Load ChromaDB at startup
print("Loading ChromaDB index...")
_chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
_collection = _chroma_client.get_or_create_collection("financebench")
print(f"Loaded {_collection.count()} chunks from ChromaDB")

_llm = genai.GenerativeModel(
    model_name="gemini-2.0-flash",
    system_instruction=SYSTEM_PROMPT,
    generation_config=genai.types.GenerationConfig(
        temperature=0.0,
        max_output_tokens=1024,
    ),
)

app = FastAPI(title="Financial RAG", version="1.0.0")

# ── CORS Middleware ───────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


def detect_companies(question: str) -> list[str]:
    """Detect which specific companies are mentioned in the question."""
    q_lower = question.lower()
    found = []
    for alias, code in COMPANY_ALIASES.items():
        if alias in q_lower and code not in found:
            found.append(code)
    return found


def is_cross_company_question(question: str) -> bool:
    """Detect if the question asks to compare across companies."""
    cross_keywords = [
        "which company", "highest", "lowest", "most", "least",
        "best", "worst", "compare", "comparison", "across companies",
        "among the", "of the five", "of the four", "of the 4",
        "all companies", "each company",
        "rank", "ranking",
    ]
    q_lower = question.lower()
    companies_mentioned = detect_companies(question)
    has_cross_keyword = any(kw in q_lower for kw in cross_keywords)
    # Cross-company if: comparative keyword + not exactly 1 company
    return has_cross_keyword and len(companies_mentioned) != 1


def augment_query(question: str) -> str:
    """Augment the query with domain-specific keywords for better retrieval."""
    q_lower = question.lower()
    augmentations = []

    # Risk factor boosting
    if any(kw in q_lower for kw in ["risk", "risk factor", "risks"]):
        augmentations.append("risk factors disclosed risks uncertainties")

    # Segment/product boosting
    if any(kw in q_lower for kw in ["segment", "aws", "iphone", "ipad", "mac",
                                      "azure", "cloud", "streaming", "product"]):
        augmentations.append("segment revenue breakdown product category")

    # Margin/profitability boosting
    if any(kw in q_lower for kw in ["margin", "gross margin", "operating margin",
                                      "net margin", "profitability"]):
        augmentations.append("gross profit operating income net income revenue margin")

    # Revenue boosting
    if any(kw in q_lower for kw in ["revenue", "sales", "net sales", "total revenue"]):
        augmentations.append("total net revenue sales consolidated statements")

    # Year-over-year boosting
    if any(kw in q_lower for kw in ["change", "growth", "increase", "decrease",
                                      "year-over-year", "yoy", "compared to"]):
        augmentations.append("prior year previous year change increase decrease")

    if augmentations:
        return question + " " + " ".join(augmentations)
    return question


def embed_query(text: str) -> list[float]:
    """Embed a single query string using Gemini text-embedding-004."""
    result = genai.embed_content(
        model="models/gemini-embedding-001",
        content=text,
        task_type="RETRIEVAL_QUERY",
    )
    return result["embedding"]


def retrieve_chunks(question: str, top_k: int) -> list[dict]:
    """
    Smart retrieval:
    - Cross-company questions: fetch chunks from EACH company to ensure coverage
    - Single-company questions: filter by company, fetch top_k
    - Generic questions: fetch top_k without filter
    """
    augmented_question = augment_query(question)
    q_embedding = embed_query(augmented_question)
    companies_mentioned = detect_companies(question)
    cross_company = is_cross_company_question(question)

    results = []

    if cross_company:
        # Fetch at least 4 chunks per company for fair comparison
        per_company_k = max(4, top_k // len(ALL_COMPANIES) + 2)
        for company in ALL_COMPANIES:
            try:
                r = _collection.query(
                    query_embeddings=[q_embedding],
                    n_results=per_company_k,
                    where={"company": company},
                    include=["documents", "metadatas", "distances"],
                )
                for doc, meta, dist in zip(
                    r["documents"][0], r["metadatas"][0], r["distances"][0]
                ):
                    results.append({
                        "text": doc,
                        "metadata": meta,
                        "score": 1 - dist,  # cosine distance → similarity
                    })
            except Exception:
                continue  # skip if company has no chunks

    elif len(companies_mentioned) == 1:
        # Single company — filter for precision
        r = _collection.query(
            query_embeddings=[q_embedding],
            n_results=min(top_k + 5, 15),
            where={"company": companies_mentioned[0]},
            include=["documents", "metadatas", "distances"],
        )
        for doc, meta, dist in zip(
            r["documents"][0], r["metadatas"][0], r["distances"][0]
        ):
            results.append({
                "text": doc,
                "metadata": meta,
                "score": 1 - dist,
            })

    elif len(companies_mentioned) > 1:
        # Multiple specific companies mentioned — fetch from each
        per_company_k = max(3, top_k // len(companies_mentioned) + 2)
        for company in companies_mentioned:
            try:
                r = _collection.query(
                    query_embeddings=[q_embedding],
                    n_results=per_company_k,
                    where={"company": company},
                    include=["documents", "metadatas", "distances"],
                )
                for doc, meta, dist in zip(
                    r["documents"][0], r["metadatas"][0], r["distances"][0]
                ):
                    results.append({
                        "text": doc,
                        "metadata": meta,
                        "score": 1 - dist,
                    })
            except Exception:
                continue

    else:
        # Generic — no filter, rely on similarity
        r = _collection.query(
            query_embeddings=[q_embedding],
            n_results=min(top_k + 5, 15),
            include=["documents", "metadatas", "distances"],
        )
        for doc, meta, dist in zip(
            r["documents"][0], r["metadatas"][0], r["distances"][0]
        ):
            results.append({
                "text": doc,
                "metadata": meta,
                "score": 1 - dist,
            })

    # Sort by similarity score descending
    results.sort(key=lambda x: x["score"], reverse=True)

    # Deduplicate: if same page retrieved twice (table + text), keep highest score
    seen_pages = set()
    deduped = []
    for r in results:
        page_key = f"{r['metadata']['document']}_p{r['metadata']['page']}"
        if page_key not in seen_pages:
            seen_pages.add(page_key)
            deduped.append(r)

    # For cross-company, return more chunks to ensure coverage
    if cross_company:
        return deduped[:max(top_k, 16)]
    return deduped[:max(top_k, 10)]


def build_context(chunks: list[dict]) -> str:
    """Build the context string to pass to the LLM."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        company_name = COMPANY_NAMES.get(meta["company"], meta["company"])
        doc_title = DOC_TITLES.get(meta["document"], meta["document"])
        header = f"[SOURCE {i}: {company_name} | {doc_title} | Page {meta['page']} | Section: {meta.get('section', 'N/A')}]"
        parts.append(f"{header}\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)


def pick_best_excerpt(text: str, max_len: int = 250) -> str:
    """Pick the most informative excerpt, preferring lines with $ or %."""
    lines = text.replace("[TABLE]\n", "").split("\n")
    # Prefer lines with dollar signs or percentages
    financial_lines = [
        l.strip() for l in lines
        if ("$" in l or "%" in l) and len(l.strip()) > 20
    ]
    if financial_lines:
        excerpt = " | ".join(financial_lines)[:max_len]
    else:
        excerpt = text[:max_len]
    return excerpt.strip().replace("\n", " ")


def extract_citations(chunks: list[dict], answer: str) -> list[dict]:
    """
    Build citations. Prioritize chunks whose content is actually referenced
    in the answer. Always return at least 1 citation.
    """
    citations = []
    answer_lower = answer.lower()

    # Score each chunk by how relevant it seems to the answer
    scored = []
    for chunk in chunks:
        meta = chunk["metadata"]
        company_name = COMPANY_NAMES.get(meta["company"], meta["company"])

        # Check if company name appears in answer
        relevance = 0
        if company_name.lower() in answer_lower:
            relevance += 2
        if meta["company"].lower() in answer_lower:
            relevance += 1
        # Check if any numbers from the chunk appear in the answer
        numbers = re.findall(r'\$[\d,.]+|\d+\.?\d*%|\d{1,3}(?:,\d{3})+', chunk["text"])
        for num in numbers:
            clean = num.replace("$", "").replace(",", "").replace("%", "")
            if len(clean) >= 3 and clean[:8] in answer:
                relevance += 3
                break
        relevance += chunk["score"]
        scored.append((relevance, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Take top 3 most relevant
    seen_companies = set()
    for _, chunk in scored[:5]:  # iterate more to pick diverse citations
        meta = chunk["metadata"]
        company_name = COMPANY_NAMES.get(meta["company"], meta["company"])
        doc_title = DOC_TITLES.get(meta["document"], meta["document"])

        # Pick the best excerpt (prefer lines with $ or %)
        excerpt = pick_best_excerpt(chunk["text"])

        citations.append({
            "company": company_name,
            "document": doc_title,
            "page": meta.get("page"),
            "section": meta.get("section", "Annual Report"),
            "excerpt": excerpt,
        })
        seen_companies.add(meta["company"])

        if len(citations) >= 3:
            break

    # Guarantee at least 1 citation
    if not citations and chunks:
        meta = chunks[0]["metadata"]
        citations.append({
            "company": COMPANY_NAMES.get(meta["company"], meta["company"]),
            "document": DOC_TITLES.get(meta["document"], meta["document"]),
            "page": meta.get("page"),
            "section": meta.get("section", "Annual Report"),
            "excerpt": pick_best_excerpt(chunks[0]["text"]),
        })

    return citations


# ── Embedded Frontend UI ──────────────────────────────────────────────────────

HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>FinSight RAG</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{--bg:#0a0e1a;--surface:#111827;--border:#1e2d40;--accent:#00d4aa;--accent-blue:#3b82f6;--amber:#f59e0b;--text:#f1f5f9;--text-secondary:#94a3b8;--text-muted:#475569;--red:#ef4444}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--text);background-image:radial-gradient(circle,#1e2d40 1px,transparent 1px);background-size:28px 28px}
.mono{font-family:'JetBrains Mono',monospace}
.top-bar{height:3px;width:100%;background:linear-gradient(90deg,#00d4aa,#3b82f6,#00d4aa);background-size:200% 100%;animation:shimmer 3s infinite linear;position:fixed;top:0;left:0;z-index:100}
@keyframes shimmer{0%{background-position:200% 0}100%{background-position:0 0}}
.github-link{position:fixed;top:20px;right:24px;color:var(--text-muted);z-index:99}
.github-link:hover{color:var(--text)}
.layout{max-width:1200px;margin:0 auto;padding:24px;margin-top:16px;display:grid;grid-template-columns:340px 1fr;gap:24px}
@media(max-width:768px){.layout{grid-template-columns:1fr}}
.header{margin-bottom:20px;display:flex;align-items:center;gap:10px}
.header h1{font-size:1.25rem;font-weight:700;line-height:1.2}
.header p{font-size:0.8rem;color:var(--text-secondary)}
.status-bar{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:10px 14px;display:flex;justify-content:space-between;align-items:center;margin-bottom:20px}
.status-left{display:flex;align-items:center;gap:6px;font-size:0.75rem}
.status-dot{width:8px;height:8px;background:#22c55e;border-radius:50%}
.status-right{font-size:0.7rem;color:var(--text-muted)}
.section-label{font-size:0.7rem;text-transform:uppercase;letter-spacing:0.08em;color:var(--text-muted);margin-bottom:8px;font-weight:600}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:20px}
.chip{background:var(--surface);border:1px solid var(--border);border-radius:20px;padding:5px 12px;font-size:0.72rem;color:var(--text-secondary);cursor:pointer;transition:0.2s}
.chip:hover{border-color:var(--accent);color:var(--accent);background:#0d1f2d}
.doc-card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:10px 12px;margin-bottom:8px;display:flex;align-items:center;gap:10px}
.doc-avatar{width:32px;height:32px;border-radius:6px;color:#fff;font-weight:700;font-size:0.85rem;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.doc-name{font-size:0.8rem;font-weight:600}
.doc-meta{font-size:0.7rem;color:var(--text-muted);font-family:'JetBrains Mono',monospace;display:flex;align-items:center;margin-top:2px}
.doc-year{font-size:0.65rem;border-radius:4px;padding:1px 6px;margin-left:4px}
.query-card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:20px;margin-bottom:20px}
.query-label{font-size:0.8rem;font-weight:600;color:var(--text-secondary);text-transform:uppercase;letter-spacing:0.06em;margin-bottom:10px;display:block}
#questionInput{width:100%;background:#0d1525;border:1px solid var(--border);border-radius:8px;padding:12px;color:var(--text);font-size:0.875rem;font-family:'Inter',sans-serif;line-height:1.6;resize:vertical;transition:0.2s}
#questionInput:focus{border-color:var(--accent);outline:none}
@keyframes shake{0%,100%{transform:translateX(0)}25%{transform:translateX(-6px)}50%{transform:translateX(6px)}75%{transform:translateX(-6px)}}
.shake{animation:shake 0.4s}
.hints span{font-size:0.72rem;color:var(--text-muted)}
.hints kbd{background:#1e2d40;border:1px solid #2d3f55;border-radius:4px;padding:1px 5px;font-family:'JetBrains Mono',monospace;font-size:0.68rem}
#submitBtn{background:var(--accent);color:#0a0e1a;font-weight:600;font-size:0.85rem;padding:9px 20px;border-radius:8px;border:none;cursor:pointer;transition:0.2s}
#submitBtn:hover{background:#00b894}
#submitBtn:disabled{opacity:0.5;cursor:not-allowed}
.results-area{min-height:400px}
.state-layer{display:none}
.state-layer.active{display:block}
.empty-state{display:flex;flex-direction:column;align-items:center;padding:60px 20px;gap:16px;text-align:center}
.empty-title{font-size:1rem;font-weight:500;color:var(--text-secondary)}
.empty-sub{font-size:0.8rem;color:var(--text-muted)}
.loading-state{display:flex;flex-direction:column;align-items:center;padding:40px 20px}
.pulse-circle{width:48px;height:48px;border-radius:50%;border:2px solid var(--accent);animation:pulse 1.5s infinite ease-in-out}
@keyframes pulse{0%{transform:scale(1);opacity:1}50%{transform:scale(1.15);opacity:0.5}100%{transform:scale(1);opacity:1}}
.loading-text{font-size:0.875rem;color:var(--text-secondary);margin-top:16px}
.steps-row{display:flex;gap:8px;margin-top:16px}
.step-pill{font-size:0.7rem;padding:3px 10px;border-radius:20px;background:var(--surface);border:1px solid var(--border);color:var(--text-muted);transition:0.3s}
.step-pill.active{border-color:var(--accent);color:var(--accent)}
#resultState{opacity:0;transition:opacity 0.3s ease}
.answer-card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:20px;margin-bottom:16px}
.ans-header{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}
.ans-label{font-size:0.7rem;text-transform:uppercase;letter-spacing:0.1em;color:var(--text-muted)}
.badges{display:flex;gap:8px}
.badge-conf{border:1px solid var(--accent);color:var(--accent);padding:2px 10px;border-radius:20px;font-size:0.72rem}
.badge-lat{border:1px solid var(--amber);color:var(--amber);padding:2px 10px;border-radius:20px;font-size:0.72rem}
.answer-text{font-size:0.875rem;line-height:1.8;color:var(--text)}
.answer-text p{margin-bottom:6px}
.btn-copy{background:transparent;border:1px solid var(--border);color:var(--text-muted);border-radius:6px;padding:4px 12px;font-size:0.72rem;cursor:pointer;float:right;margin-top:8px}
.btn-copy:hover{border-color:var(--accent);color:var(--accent)}
.ans-footer{border-top:1px solid var(--border);margin-top:40px;padding-top:10px;text-align:center;font-size:0.68rem;color:var(--text-muted)}
.cit-header-row{display:flex;align-items:center;margin-bottom:10px}
.cit-badge{background:rgba(0,212,170,0.15);color:var(--accent);border-radius:20px;padding:1px 8px;font-size:0.72rem;font-weight:600;margin-left:8px}
.cit-list{display:flex;flex-direction:column;gap:10px}
.cit-card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:14px 16px}
.cit-card-head{display:flex;align-items:center;gap:10px}
.cit-avatar{width:28px;height:28px;border-radius:6px;color:#fff;font-size:0.75rem;font-weight:700;text-align:center;line-height:28px;flex-shrink:0}
.cit-co{font-size:0.8rem;font-weight:600}
.cit-meta-row{display:flex;gap:6px;align-items:center;margin-top:2px}
.cit-doc{font-size:0.72rem;color:var(--text-muted);font-family:'JetBrains Mono',monospace}
.cit-pill-page{background:#1e2d40;border-radius:4px;padding:1px 6px;font-size:0.68rem;color:var(--text-secondary);font-family:'JetBrains Mono',monospace}
.cit-pill-sec{background:rgba(245,158,11,0.1);color:var(--amber);border-radius:4px;padding:1px 7px;font-size:0.68rem}
.cit-excerpt-box{margin-top:10px;border-left:2px solid var(--border);padding-left:10px}
.cit-excerpt{font-size:0.78rem;color:var(--text-secondary);font-style:italic;line-height:1.6;overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
.cit-more{display:block;font-size:0.7rem;color:var(--accent);cursor:pointer;margin-top:4px;text-decoration:none}
.error-box{background:rgba(239,68,68,0.08);border:1px solid rgba(239,68,68,0.3);border-radius:12px;padding:20px}
.error-title{font-weight:600;color:var(--red);font-size:0.875rem;margin-bottom:4px}
.error-msg{font-size:0.78rem;color:var(--text-secondary)}
.error-detail{background:#0a0e1a;border:1px solid var(--border);border-radius:6px;padding:10px;font-size:0.72rem;font-family:'JetBrains Mono',monospace;color:var(--text-muted);white-space:pre-wrap;overflow-x:auto;margin-top:8px}
</style></head><body>
<div class="top-bar"></div>
<a href="#" target="_blank" class="github-link"><svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/></svg></a>
<div class="layout">
<div class="left-col">
<div class="header">
<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#00d4aa" stroke-width="2" stroke-linejoin="round"><polygon points="12 2 2 7 2 17 12 22 22 17 22 7 12 2"></polygon></svg>
<div><h1>FinSight <span style="color:var(--accent)">RAG</span></h1><p>Financial Research Assistant</p></div>
</div>
<div class="status-bar"><div class="status-left"><div class="status-dot"></div> System Online</div><div class="status-right mono">gemini-1.5-flash</div></div>
<div class="section-label">Try an example</div>
<div class="chips" id="chipsArea"></div>
<div class="section-label">Indexed Documents</div>
<div id="docsArea"></div>
</div>
<div class="right-col">
<div class="query-card">
<span class="query-label">Ask a Financial Question</span>
<textarea id="questionInput" rows="3" placeholder="e.g. What was Apple's gross margin in FY2022?"></textarea>
<div style="display:flex;justify-content:space-between;align-items:center;margin-top:10px">
<div class="hints"><span><kbd>Enter</kbd> to submit &middot; <kbd>Shift+Enter</kbd> for new line</span></div>
<button id="submitBtn">Ask Question &rarr;</button>
</div></div>
<div class="results-area" id="resultsArea">
<div class="state-layer active" id="emptyState"><div class="empty-state">
<svg width="64" height="64" viewBox="0 0 24 24" stroke="var(--accent)" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="11" y1="8" x2="11" y2="14"/><line x1="8" y1="11" x2="14" y2="11"/></svg>
<div><div class="empty-title">Ask a question to get started</div><div class="empty-sub">Your answer and source citations will appear here</div></div>
</div></div>
<div class="state-layer" id="loadingState"><div class="loading-state">
<div class="pulse-circle"></div><div class="loading-text">Searching documents...</div>
<div class="steps-row"><div class="step-pill" id="step1">&#9312; Retrieving</div><div class="step-pill" id="step2">&#9313; Reasoning</div><div class="step-pill" id="step3">&#9314; Formatting</div></div>
</div></div>
<div class="state-layer" id="errorState"><div class="error-box"><div class="error-title">&#9888; Query Failed</div><div class="error-msg" id="errorMsg"></div><pre class="error-detail" id="errorDetail"></pre></div></div>
<div class="state-layer" id="resultState">
<div class="answer-card">
<div class="ans-header"><div class="ans-label">Answer</div><div class="badges"><div class="badge-conf mono" id="confidenceBadge"></div><div class="badge-lat mono" id="latencyBadge"></div></div></div>
<div class="answer-text" id="answerText"></div>
<button class="btn-copy" id="copyBtn">Copy Answer</button><div style="clear:both"></div>
<div class="ans-footer">Powered by Gemini 1.5 Flash &middot; ChromaDB &middot; Gemini Embeddings</div>
</div>
<div class="cit-header-row"><div class="ans-label" style="margin:0">Sources</div><div class="cit-badge" id="citationCount">0</div></div>
<div class="cit-list" id="citationsList"></div>
</div></div></div></div>
<script>
const API_BASE="";
const questionInput=document.getElementById("questionInput");
const submitBtn=document.getElementById("submitBtn");
const emptyState=document.getElementById("emptyState");
const loadingState=document.getElementById("loadingState");
const errorState=document.getElementById("errorState");
const resultState=document.getElementById("resultState");
let isLoading=false,stepTimers=[];
const chipData=[
{l:"Apple FY2022 total revenue",q:"What was Apple's total revenue in FY2022?"},
{l:"Compare all operating margins",q:"Compare the operating margins of Apple, Microsoft, Amazon, and Netflix."},
{l:"Apple key risk factors",q:"What are Apple's key risk factors disclosed in their annual report?"},
{l:"Microsoft cloud revenue YoY",q:"How did Microsoft's cloud revenue grow year-over-year?"},
{l:"Highest net income company",q:"Which company had the highest net income among Apple, Microsoft, Amazon, and Netflix?"},
{l:"Netflix operating margin FY2022",q:"What was Netflix's operating margin in FY2022?"}
];
const chipsArea=document.getElementById("chipsArea");
chipData.forEach(c=>{let b=document.createElement("button");b.className="chip";b.innerText=c.l;b.onclick=()=>{questionInput.value=c.q;questionInput.focus()};chipsArea.appendChild(b)});
const docsInfo=[
{co:"Apple Inc.",code:"APPLE_2022_10K",yr:"2022",color:"#3b82f6"},
{co:"Microsoft Corporation",code:"MICROSOFT_2023_10K",yr:"2023",color:"#8b5cf6"},
{co:"Amazon.com Inc.",code:"AMAZON_2022_10K",yr:"2022",color:"#f97316"},
{co:"Netflix Inc.",code:"NETFLIX_2022_10K",yr:"2022",color:"#e50914"}
];
const docsArea=document.getElementById("docsArea");
docsInfo.forEach(d=>{docsArea.insertAdjacentHTML("beforeend",`<div class="doc-card" style="border-left:3px solid ${d.color}"><div class="doc-avatar" style="background:${d.color}">${d.co[0]}</div><div><div class="doc-name">${d.co}</div><div class="doc-meta">${d.code} <span class="doc-year" style="background:${d.color}26;color:${d.color}">${d.yr}</span></div></div></div>`)});
function clearSteps(){stepTimers.forEach(t=>clearTimeout(t));stepTimers=[];["step1","step2","step3"].forEach(s=>document.getElementById(s).classList.remove("active"))}
function hideAll(){[emptyState,loadingState,errorState,resultState].forEach(e=>e.classList.remove("active"));resultState.style.opacity="0"}
async function submitQuery(){
const question=questionInput.value.trim();
if(!question){questionInput.classList.remove("shake");void questionInput.offsetWidth;questionInput.classList.add("shake");setTimeout(()=>questionInput.classList.remove("shake"),400);return}
if(isLoading)return;
isLoading=true;submitBtn.disabled=true;hideAll();loadingState.classList.add("active");clearSteps();
stepTimers.push(setTimeout(()=>document.getElementById("step1").classList.add("active"),500));
stepTimers.push(setTimeout(()=>document.getElementById("step2").classList.add("active"),2000));
stepTimers.push(setTimeout(()=>document.getElementById("step3").classList.add("active"),3500));
const startTime=Date.now();
try{const res=await fetch(API_BASE+"/query",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question,top_k:8})});
if(!res.ok)throw new Error("HTTP "+res.status);const data=await res.json();renderResult(data,startTime);
}catch(err){renderError("Failed to fetch response.",err.message)}finally{isLoading=false;submitBtn.disabled=false;clearSteps();loadingState.classList.remove("active")}}
function getCoColor(n){if(!n)return"var(--accent)";const l=n.toLowerCase();if(l.includes("apple"))return"#3b82f6";if(l.includes("microsoft"))return"#8b5cf6";if(l.includes("amazon"))return"#f97316";if(l.includes("netflix"))return"#e50914";return"var(--accent)"}
function formatAnswer(text){if(!text)return"";let lines=text.split("\n").filter(l=>l.trim()!=="");let html=lines.map(l=>"<p>"+l+"</p>").join("");
const rx=/(\$[\d,]+(?:\.\d+)?(?:\s*(?:billion|million|B|M|K))?|[\d,]+(?:\.\d+)?%|\b\d{4}\b)/g;
return html.replace(rx,'<span class="mono" style="color:var(--amber);font-weight:500">$1</span>')}
function buildCitationCard(cit){const c=getCoColor(cit.company||"");const ch=(cit.company||"X")[0].toUpperCase();const pg=cit.page?"p. "+cit.page:"--";
return `<div class="cit-card" style="border-left:3px solid ${c}"><div class="cit-card-head"><div class="cit-avatar" style="background:${c}">${ch}</div><div class="cit-info"><div class="cit-co">${cit.company||"Unknown"}</div><div class="cit-meta-row"><span class="cit-doc">${cit.document||""}</span><span class="cit-pill-page">${pg}</span><span class="cit-pill-sec">${cit.section||"General"}</span></div></div></div><div class="cit-excerpt-box"><div class="cit-excerpt" id="exc${Math.random().toString(36).slice(2)}">${cit.excerpt||""}</div><a class="cit-more" onclick="var e=this.previousElementSibling;if(e.style.webkitLineClamp==='unset'){e.style.webkitLineClamp='2';this.innerText='Show more'}else{e.style.webkitLineClamp='unset';this.innerText='Show less'}">Show more</a></div></div>`}
function renderResult(data,startTime){hideAll();
document.getElementById("answerText").innerHTML=formatAnswer(data.answer);
const cb=document.getElementById("confidenceBadge");if(data.confidence!==undefined){cb.style.display="block";cb.innerText=Math.round(data.confidence*100)+"% confidence"}else{cb.style.display="none"}
const lb=document.getElementById("latencyBadge");const lat=data.latency_ms!==undefined?data.latency_ms:(Date.now()-startTime);lb.style.display="block";lb.innerText="\u23F1 "+(lat/1000).toFixed(1)+"s";
const arr=data.citations||[];document.getElementById("citationCount").innerText=arr.length;
document.getElementById("citationsList").innerHTML=arr.map(buildCitationCard).join("");
resultState.classList.add("active");requestAnimationFrame(()=>resultState.style.opacity="1");
setTimeout(()=>resultState.scrollIntoView({behavior:"smooth",block:"start"}),100)}
function renderError(msg,detail){hideAll();errorState.classList.add("active");document.getElementById("errorMsg").innerText=msg;document.getElementById("errorDetail").innerText=detail||"Unknown error"}
submitBtn.addEventListener("click",submitQuery);
questionInput.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();submitQuery()}});
document.getElementById("copyBtn").addEventListener("click",function(){const t=document.getElementById("answerText").innerText;navigator.clipboard.writeText(t).then(()=>{let o=this.innerText;this.innerText="\u2713 Copied!";setTimeout(()=>this.innerText=o,2000)})});
</script></body></html>"""  # noqa: E501


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return HTMLResponse(content=HTML_CONTENT)


@app.get("/health")
def health():
    return {"status": "ok", "model": "gemini-1.5-flash", "version": "1.0.0"}


@app.post("/query")
def query(body: QueryRequest):
    t0 = time.monotonic()

    # 1. Retrieve relevant chunks
    chunks = retrieve_chunks(body.question, body.top_k)
    if not chunks:
        return {
            "answer": "No relevant documents found for this question.",
            "citations": [],
            "confidence": 0.0,
            "latency_ms": round((time.monotonic() - t0) * 1000),
        }

    # 2. Build context
    context = build_context(chunks)

    # 3. Call Gemini
    prompt = f"""Context from SEC 10-K annual reports:

{context}

---

Question: {body.question}

Answer (cite sources for every number):"""

    try:
        response = _llm.generate_content(prompt)
        answer = response.text.strip()
    except Exception as e:
        answer = f"Error generating answer: {str(e)}"

    # 4. Extract citations
    citations = extract_citations(chunks, answer)

    # 5. Compute confidence as avg similarity of top chunks
    top_scores = [c["score"] for c in chunks[:3]]
    confidence = round(sum(top_scores) / len(top_scores), 3) if top_scores else 0.0

    latency_ms = round((time.monotonic() - t0) * 1000)

    return {
        "answer": answer,
        "citations": citations,
        "confidence": confidence,
        "latency_ms": latency_ms,
    }


@app.get("/info")
def info():
    return {
        "team": "your-team-name",
        "embedding_model": "text-embedding-004",
        "llm": "gemini-1.5-flash",
        "vector_store": "ChromaDB",
        "chunking_strategy": "page-level with dual table extraction",
        "documents": list(DOC_TITLES.values()),
    }
