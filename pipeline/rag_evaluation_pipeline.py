"""
Domain-Specific RAG Evaluation Pipeline
========================================
Base LLM vs Traditional RAG vs Advanced RAG (Hierarchical + Hybrid + Reranking)

Metrics: BLEU, ROUGE-1/2/L, Precision, Recall, F1, Faithfulness, Correctness,
         Context Precision, Recall@5, Recall@10, Hit Rate, MRR

Evaluated on 50 Q/A pairs from a technical textbook (AI / DBMS).

Setup
-----
1. Install dependencies:
       pip install -r requirements.txt
   (see bottom of this file for the full requirements list)

2. Install system packages (Linux / WSL):
       sudo apt-get install -y tesseract-ocr poppler-utils

3. Set your Gemini API key:
       export GEMINI_API_KEY="your-key-here"
   or create a .env file with:
       GEMINI_API_KEY=your-key-here

4. Place your files:
       - textbook PDF  → update PDF_PATH below
       - evaluation dataset (JSON) → update DATASET_PATH below

5. Run:
       python rag_evaluation_pipeline.py
"""

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Imports & Configuration
# ─────────────────────────────────────────────────────────────────────────────

import os
import re
import json
import time
import uuid
import numpy as np
import pandas as pd
from collections import Counter
from datetime import datetime
from tqdm import tqdm

# ── API key ──────────────────────────────────────────────────────────────────
# Reads from environment variable. You can also use python-dotenv:
#   from dotenv import load_dotenv; load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    raise EnvironmentError(
        "GEMINI_API_KEY not set. Export it or add it to a .env file."
    )

# ── File paths ────────────────────────────────────────────────────────────────
PDF_PATH     = "textbook.pdf"          # ← path to your textbook PDF
DATASET_PATH = "dataset.json"          # ← path to your evaluation dataset (JSON)
OUTPUT_CSV   = "rag_evaluation_results.csv"

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — NLTK Setup
# ─────────────────────────────────────────────────────────────────────────────

import nltk
nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
print("NLTK data ready.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — LLM Initialisation
# ─────────────────────────────────────────────────────────────────────────────

import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI

genai.configure(api_key=GEMINI_API_KEY)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.1,
    max_retries=3,
)
print("Gemini LLM initialised (gemini-2.5-flash).")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — Rate-Limit-Aware LLM Invoker
# ─────────────────────────────────────────────────────────────────────────────

# Gemini Free Tier: 15 requests per minute → 4 s/request minimum.
# _CALL_DELAY is set conservatively at 4.5 s to stay safely under the limit.
_CALL_DELAY       = 4.5
_HEAVY_CALL_DELAY = 10.0   # for payloads with large token counts


def safe_llm_invoke(prompt: str, is_heavy: bool = False) -> str:
    """
    Invoke the LLM with proactive throttling and reactive backoff.
    Parses Google's 429 error messages for the exact requested wait time.
    Retries up to 8 times before returning 'ERROR'.
    """
    backoff_fallback = 65   # standard minute-reset fallback (seconds)

    for attempt in range(8):
        try:
            result = llm.invoke(prompt)
            time.sleep(_HEAVY_CALL_DELAY if is_heavy else _CALL_DELAY)
            return result.content

        except Exception as exc:
            error_msg = str(exc)

            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                match = re.search(r"Please retry in ([\d\.]+)s", error_msg)
                if match:
                    wait = float(match.group(1)) + 2.0
                    print(f"  [Rate Limit] Google wait: {wait:.2f}s "
                          f"(attempt {attempt + 1}/8)")
                    time.sleep(wait)
                else:
                    print(f"  [Rate Limit] Fallback wait: {backoff_fallback}s "
                          f"(attempt {attempt + 1}/8)")
                    time.sleep(backoff_fallback)
                    backoff_fallback = min(backoff_fallback * 1.5, 300)
            else:
                print(f"  [LLM Error] {error_msg[:150]}")
                time.sleep(10)

    return "ERROR"


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — Load the Textbook PDF
# ─────────────────────────────────────────────────────────────────────────────

from langchain_community.document_loaders import PyPDFLoader

print("Loading PDF …")
loader    = PyPDFLoader(PDF_PATH)
documents = loader.load()

# Truncated full-text for the Base LLM (~60 000 chars ≈ 15 000 tokens)
MAX_BASE_CHARS      = 60_000
full_text_truncated = "\n".join(d.page_content for d in documents)[:MAX_BASE_CHARS]

print(f"Pages loaded   : {len(documents)}")
print(f"Base-LLM chars : {len(full_text_truncated):,}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — Build Retrieval Indexes
# ─────────────────────────────────────────────────────────────────────────────

from langchain_text_splitters  import RecursiveCharacterTextSplitter
from langchain_huggingface     import HuggingFaceEmbeddings
from langchain_chroma          import Chroma
from langchain_core.documents  import Document
from sentence_transformers     import CrossEncoder
from rank_bm25                 import BM25Okapi

# ── Shared models ─────────────────────────────────────────────────────────────
print("Loading embedding model …")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("  Embedding model + reranker ready.")

# ── Traditional RAG index (512 / 64, no metadata) ────────────────────────────
print("\nBuilding Traditional RAG index …")
trad_splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)
trad_chunks   = trad_splitter.split_documents(documents)
trad_chunks   = [c for c in trad_chunks if c.page_content.strip()]
trad_db       = Chroma.from_documents(
    trad_chunks, embedding_model, collection_name="trad_rag"
)
print(f"  Traditional RAG: {len(trad_chunks)} chunks indexed.")

# ── Advanced RAG index (hierarchical + BM25) ─────────────────────────────────
print("\nBuilding Advanced RAG index …")

_SECTION_RE = re.compile(
    r"^(\d+)\.(\d+)(?:\.(\d+))?(?:\.(\d+))?\s+([A-Z][^\n]{3,60})",
    re.MULTILINE,
)


def _detect_section(text: str) -> dict:
    m = _SECTION_RE.search(text)
    if not m:
        return {"chapter": "", "section": "", "title": ""}
    parts   = [p for p in m.groups()[:4] if p]
    section = ".".join(parts)
    return {"chapter": parts[0] if parts else "", "section": section,
            "title": m.group(5).strip()}


# Parent: 1024 / 128  |  Child: 384 / 64
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=128)
child_splitter  = RecursiveCharacterTextSplitter(chunk_size=384,  chunk_overlap=64)

parent_store: dict = {}    # pid -> Document
child_docs:   list = []
bm25_corpus:  list = []    # tokenised parent text (parallel to bm25_pids)
bm25_pids:    list = []    # pid order matching bm25_corpus

for doc in documents:
    page_num = doc.metadata.get("page", 0)
    for p_doc in parent_splitter.split_documents([doc]):
        if not p_doc.page_content.strip():
            continue
        pid      = str(uuid.uuid4())
        sec_meta = _detect_section(p_doc.page_content)
        p_doc.metadata = {
            **p_doc.metadata,
            "parent_id": pid,
            "chapter":   sec_meta["chapter"],
            "section":   sec_meta["section"],
            "title":     sec_meta["title"],
            "page":      page_num,
        }
        parent_store[pid] = p_doc
        bm25_corpus.append(p_doc.page_content.lower().split())
        bm25_pids.append(pid)
        for c_doc in child_splitter.split_documents([p_doc]):
            if c_doc.page_content.strip():
                c_doc.metadata = {**p_doc.metadata, "parent_id": pid}
                child_docs.append(c_doc)

bm25_index = BM25Okapi(bm25_corpus)
adv_db     = Chroma.from_documents(
    child_docs, embedding_model, collection_name="adv_rag"
)

print(f"  Parents: {len(parent_store)}")
print(f"  Children: {len(child_docs)}")
print(f"  BM25 corpus entries: {len(bm25_corpus)}")
print("  Advanced RAG index ready.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — Pipeline Runner Functions
# ─────────────────────────────────────────────────────────────────────────────

# ── Query analysis patterns ───────────────────────────────────────────────────
_DBMS_CONCEPTS = [
    "DBMS", "File System", "File Processing", "Storage Manager",
    "Data Independence", "Logical Data Independence", "Three-Schema",
    "Database Administrator", "DBA", "Query Processor",
    "DDL", "DML", "DCL", "TCL", "WHERE", "HAVING", "GROUP BY",
    "EXISTS", "NOT EXISTS", "UNIQUE", "NULL", "Primary Key", "Foreign Key",
    "Weak Entity", "Relationship Set", "Conceptual Schema", "External Schema",
]
_CONCEPT_PAT   = re.compile(
    r"\b(" + "|".join(re.escape(c) for c in _DBMS_CONCEPTS) + r")\b",
    re.IGNORECASE,
)
_SECTION_PAT   = re.compile(
    r"(?:Chapter|Section)\s*(\d+(?:\.\d+)*)|\b(\d+\.\d+\.\d+)\b",
    re.IGNORECASE,
)
_SQL_CLAUSE_PAT = re.compile(
    r"\b(?:SELECT|FROM|WHERE|GROUP BY|HAVING|ORDER BY|INSERT|UPDATE|DELETE|"
    r"CREATE|ALTER|DROP)\b",
    re.IGNORECASE,
)
_LOGIC_PAT = re.compile(
    r"\b(?:UNKNOWN AND FALSE|UNKNOWN OR TRUE|NOT UNKNOWN)\b"
    r"|[A-Za-z_]+\([A-Za-z_, ]+\)"
)


def analyze_query(question: str) -> dict:
    concepts    = list(dict.fromkeys(m.group(1) for m in _CONCEPT_PAT.finditer(question)))
    sections    = [m.group(1) or m.group(2) for m in _SECTION_PAT.finditer(question)]
    sql_clauses = _SQL_CLAUSE_PAT.findall(question)
    logic_expr  = _LOGIC_PAT.findall(question)
    entities    = list(dict.fromkeys(concepts + sql_clauses + logic_expr))

    compare_pat    = r"\b(compare|contrast|versus|vs\.?|difference|differentiate|both|all three|each)\b"
    is_comparative = (bool(re.search(compare_pat, question, re.IGNORECASE))
                      or len(concepts) > 1)
    is_precise     = bool(
        sections or sql_clauses or logic_expr
        or re.search(
            r"exact|precise|specific|structure|enumerate|evaluate|truth table|mechanism",
            question, re.IGNORECASE,
        )
    )
    return {
        "entities":          entities,
        "concepts":          concepts,
        "section_refs":      sections,
        "sql_clauses":       sql_clauses,
        "logic_expressions": logic_expr,
        "is_comparative":    is_comparative,
        "is_precise":        is_precise,
    }


def _bm25_retrieve(query: str, k: int = 20):
    tokens  = query.lower().split()
    scores  = bm25_index.get_scores(tokens)
    top_idx = np.argsort(scores)[::-1][:k]
    return [
        (bm25_pids[i], parent_store[bm25_pids[i]], float(scores[i]))
        for i in top_idx if scores[i] > 0
    ]


def _dense_retrieve_parents(query: str, k_child: int = 20):
    child_hits    = adv_db.similarity_search(query, k=k_child)
    seen, results = set(), []
    for c in child_hits:
        pid = c.metadata.get("parent_id")
        if pid and pid not in seen and pid in parent_store:
            seen.add(pid)
            results.append((pid, parent_store[pid]))
    return results


def _rrf(dense_pids: list, bm25_pids_ranked: list, k: int = 60, top_n: int = 15):
    scores = {}
    for rank, pid in enumerate(dense_pids):
        scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank + 1)
    for rank, pid in enumerate(bm25_pids_ranked):
        scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank + 1)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [pid for pid, _ in ranked[:top_n]]


def _boost_scores(candidate_pids: list, qinfo: dict, base_scores: dict) -> dict:
    boosted = dict(base_scores)
    for pid in candidate_pids:
        doc = parent_store.get(pid)
        if not doc:
            continue
        boost = 0.0
        sec   = doc.metadata.get("section", "")
        title = doc.metadata.get("title", "").lower()
        text  = doc.page_content.lower()
        for ref in qinfo["section_refs"]:
            if ref and sec.startswith(ref):
                boost += 0.15
        for concept in qinfo["concepts"]:
            if concept.lower() in title or concept.lower() in text[:200]:
                boost += 0.10
        for sql_clause in qinfo["sql_clauses"]:
            if sql_clause.lower() in text:
                boost += 0.08
        boosted[pid] = boosted.get(pid, 0.0) + boost
    return boosted


def _multi_entity_retrieve(question: str, entities: list, k_each: int = 10):
    all_pids, seen = [], set()
    for entity in entities:
        for pid, doc in _dense_retrieve_parents(f"{entity} {question}", k_child=k_each):
            if pid not in seen:
                seen.add(pid)
                all_pids.append(pid)
    return all_pids


def compute_retrieval_metrics(retrieved_pids: list, verbatim_context: str) -> dict:
    def _tok(t):
        return set(re.sub(r"[^a-z0-9\s]", "", t.lower()).split())

    ref_tok = _tok(verbatim_context)
    if not ref_tok:
        return {"recall_at_5": 0.0, "recall_at_10": 0.0, "hit_rate": 0.0, "mrr": 0.0}

    flags = []
    for pid in retrieved_pids:
        doc = parent_store.get(pid)
        if doc:
            ov = len(_tok(doc.page_content) & ref_tok) / len(ref_tok)
            flags.append(1 if ov >= 0.15 else 0)
        else:
            flags.append(0)

    corpus_relevant = sum(
        1 for doc in parent_store.values()
        if len(_tok(doc.page_content) & ref_tok) / max(len(ref_tok), 1) >= 0.15
    )
    total_rel    = max(corpus_relevant, 1)
    recall_at_5  = sum(flags[:5])  / total_rel
    recall_at_10 = sum(flags[:10]) / total_rel
    hit_rate     = 1.0 if any(flags) else 0.0
    mrr          = next((1.0 / (r + 1) for r, f in enumerate(flags) if f), 0.0)
    return {
        "recall_at_5":  round(recall_at_5,  4),
        "recall_at_10": round(recall_at_10, 4),
        "hit_rate":     round(hit_rate,     4),
        "mrr":          round(mrr,          4),
    }


_adv_diag_log: list = []


# ── Pipeline runners ──────────────────────────────────────────────────────────

def run_base_llm(question: str) -> str:
    prompt = (
        "You are an expert engineering professor. "
        "Answer the following question from your own knowledge. "
        "Be concise and accurate.\n\n"
        f"QUESTION: {question}\n\nANSWER:"
    )
    return safe_llm_invoke(prompt, is_heavy=False)


def run_traditional_rag(question: str):
    retriever = trad_db.as_retriever(search_kwargs={"k": 5})
    docs      = retriever.invoke(question)
    context   = "\n\n---\n\n".join(d.page_content for d in docs)
    prompt = (
        "Answer the question STRICTLY based on the provided context. "
        "Do not add information outside the context.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\nANSWER:"
    )
    answer = safe_llm_invoke(prompt, is_heavy=False)
    return answer, context, docs


def run_advanced_rag(question: str, verbatim_context: str = ""):
    """
    Advanced RAG pipeline:
    Dense(k=20) + BM25(k=20) → RRF(top-15) → Metadata Boost → Rerank(10→5) → Gemini
    Returns: (answer, context_str, top_docs, ret_metrics, diag)
    """
    diag = {"question": question}

    # A. Query analysis (local, no LLM call)
    qinfo = analyze_query(question)
    diag["query_info"] = qinfo

    # B. Dense retrieval
    if qinfo["is_comparative"] and len(qinfo["concepts"]) > 1:
        dense_pids = _multi_entity_retrieve(question, qinfo["concepts"], k_each=10)
    else:
        dense_pids = [pid for pid, _ in _dense_retrieve_parents(question, k_child=20)]
    diag["dense_count"] = len(dense_pids)

    # C. BM25 retrieval
    bm25_results  = _bm25_retrieve(question, k=20)
    bm25_order    = [pid for pid, _, _ in bm25_results]
    diag["bm25_count"] = len(bm25_order)

    # D. Reciprocal Rank Fusion
    rrf_pids = _rrf(dense_pids, bm25_order, top_n=15)

    # E. Metadata boosting
    base_scores    = {pid: 1.0 / (i + 1) for i, pid in enumerate(rrf_pids)}
    boosted_scores = _boost_scores(rrf_pids, qinfo, base_scores)
    boosted_pids   = sorted(rrf_pids,
                             key=lambda p: boosted_scores.get(p, 0),
                             reverse=True)
    diag["boost_fired"] = any(
        boosted_scores.get(p, 0) > base_scores.get(p, 0) for p in rrf_pids
    )

    # F. CrossEncoder reranking: top 10 → top 5
    candidates = [parent_store[pid] for pid in boosted_pids[:10] if pid in parent_store]
    if candidates:
        pairs    = [[question, d.page_content] for d in candidates]
        scores   = reranker.predict(pairs)
        top_idx  = np.argsort(scores)[::-1][:5]
        top_docs = [candidates[i] for i in top_idx]
        diag["reranker_top_scores"] = [round(float(scores[i]), 4) for i in top_idx]
    else:
        top_docs = []
        diag["reranker_top_scores"] = []

    # G. Retrieval metrics (local)
    ret_metrics = compute_retrieval_metrics(
        [p for p in boosted_pids[:10]], verbatim_context
    )
    diag["retrieval_metrics"] = ret_metrics

    # H. Single Gemini call
    context = "\n\n---\n\n".join(d.page_content for d in top_docs)
    prompt  = (
        "Answer the question STRICTLY based on the provided context. "
        "Do not add information outside the context.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\nANSWER:"
    )
    answer = safe_llm_invoke(prompt, is_heavy=False)
    _adv_diag_log.append(diag)
    return answer, context, top_docs, ret_metrics, diag


print("Pipeline functions ready.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — Evaluation Metric Helpers
# ─────────────────────────────────────────────────────────────────────────────

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score               import rouge_scorer

_rouge  = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
_smooth = SmoothingFunction().method1


def _tokenize(text: str) -> list:
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).split()


def compute_lexical_metrics(generated: str, reference: str) -> dict:
    """Token-level Precision, Recall, F1, BLEU, ROUGE-1/2/L."""
    gen_tok = _tokenize(generated)
    ref_tok = _tokenize(reference)

    if not gen_tok or not ref_tok:
        return dict(precision=0, recall=0, f1=0, bleu=0, rouge1=0, rouge2=0, rougeL=0)

    gen_ctr   = Counter(gen_tok)
    ref_ctr   = Counter(ref_tok)
    common    = sum((gen_ctr & ref_ctr).values())
    precision = common / len(gen_tok)
    recall    = common / len(ref_tok)
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    bleu = sentence_bleu([ref_tok], gen_tok, smoothing_function=_smooth)
    r    = _rouge.score(reference, generated)
    return dict(
        precision = round(precision, 4),
        recall    = round(recall,    4),
        f1        = round(f1,        4),
        bleu      = round(bleu,      4),
        rouge1    = round(r["rouge1"].fmeasure, 4),
        rouge2    = round(r["rouge2"].fmeasure, 4),
        rougeL    = round(r["rougeL"].fmeasure, 4),
    )


def compute_context_precision(retrieved_docs, verbatim_context: str,
                               threshold: float = 0.15) -> float:
    """Fraction of retrieved chunks with >= threshold token overlap with the reference context."""
    if not retrieved_docs:
        return 0.0
    ref_tok = set(_tokenize(verbatim_context))
    if not ref_tok:
        return 0.0
    hits = sum(
        1 for doc in retrieved_docs
        if len(set(_tokenize(doc.page_content)) & ref_tok) / len(ref_tok) >= threshold
    )
    return round(hits / len(retrieved_docs), 4)


def llm_judge(question: str, ground_truth: str,
              context: str, generated: str) -> dict:
    """
    LLM-as-judge scoring: Faithfulness, Relevance, Correctness (0.0–1.0, step 0.1).
    For Base LLM, pass ground_truth as context so faithfulness measures
    factual alignment with the reference rather than retrieved text.
    """
    judge_prompt = f"""You are an academic grading judge. Score the generated answer.

QUESTION: {question}
GROUND TRUTH: {ground_truth}
CONTEXT (retrieved): {context[:1500] if context else 'N/A'}
GENERATED ANSWER: {generated}

Rate each dimension from 0.0 to 1.0 with 0.1 granularity:
- faithfulness  : Is the answer supported by the context (not contradicting it)?
- relevance     : Does the answer directly address the question?
- correctness   : Is the answer semantically accurate compared to the ground truth?

Respond ONLY with valid JSON, no markdown, no explanation:
{{"faithfulness": 0.0, "relevance": 0.0, "correctness": 0.0}}"""

    raw = safe_llm_invoke(judge_prompt, is_heavy=False)
    try:
        cleaned = raw.strip().replace("```json", "").replace("```", "")
        scores  = json.loads(cleaned)
        return {k: float(scores.get(k, 0.0)) for k in ("faithfulness", "relevance", "correctness")}
    except Exception:
        nums = re.findall(r"(\d+\.\d+|\d+)", raw)
        vals = [float(n) for n in nums[:3]]
        while len(vals) < 3:
            vals.append(0.0)
        return dict(faithfulness=vals[0], relevance=vals[1], correctness=vals[2])


print("Metric helpers ready.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — Load Evaluation Dataset
# ─────────────────────────────────────────────────────────────────────────────

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    raw_text = f.read()

cleaned_text = re.sub(r"\]\s*\[", ",", raw_text)
eval_dataset = json.loads(cleaned_text)[:50]

print(f"Loaded {len(eval_dataset)} evaluation items.")
print({k: sum(1 for d in eval_dataset if d["question_type"] == k)
       for k in set(d["question_type"] for d in eval_dataset)})

COLUMNS = [
    "id", "question_type", "question", "ground_truth_answer",
    # Base LLM
    "base_generated", "base_precision", "base_recall", "base_f1",
    "base_bleu", "base_rouge1", "base_rouge2", "base_rougeL",
    "base_faithfulness", "base_relevance", "base_correctness",
    # Traditional RAG
    "trad_generated", "trad_context_precision",
    "trad_precision", "trad_recall", "trad_f1",
    "trad_bleu", "trad_rouge1", "trad_rouge2", "trad_rougeL",
    "trad_faithfulness", "trad_relevance", "trad_correctness",
    # Advanced RAG — generation metrics
    "adv_generated", "adv_context_precision",
    "adv_precision", "adv_recall", "adv_f1",
    "adv_bleu", "adv_rouge1", "adv_rouge2", "adv_rougeL",
    "adv_faithfulness", "adv_relevance", "adv_correctness",
    # Advanced RAG — retrieval metrics
    "adv_recall_at_5", "adv_recall_at_10", "adv_hit_rate", "adv_mrr",
]

if os.path.exists(OUTPUT_CSV):
    print("Found checkpoint — resuming.")
    df_ckpt     = pd.read_csv(OUTPUT_CSV)
    for col in COLUMNS:
        if col not in df_ckpt.columns:
            df_ckpt[col] = None
    results_log = df_ckpt.to_dict("records")
else:
    results_log = []
    for item in eval_dataset:
        results_log.append(
            {col: None for col in COLUMNS}
            | {
                "id":                  item["id"],
                "question_type":       item["question_type"],
                "question":            item["question"],
                "ground_truth_answer": item["ground_truth_answer"],
            }
        )


def _save():
    pd.DataFrame(results_log, columns=COLUMNS).to_csv(OUTPUT_CSV, index=False)


def _get(q_id):
    for r in results_log:
        if r["id"] == q_id:
            return r
    return None


print("Dataset ready. Checkpoint system initialised.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — Phase 1: Base LLM Evaluation
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("PHASE 1 — Base LLM")
print("=" * 60)

for item in tqdm(eval_dataset, desc="Base LLM"):
    record = _get(item["id"])
    if record is None:
        continue
    if record.get("base_generated") not in (None, "", "nan") and \
       str(record.get("base_generated")) != "nan":
        continue

    ans = run_base_llm(item["question"])
    if ans == "ERROR":
        ans = ""

    lex   = compute_lexical_metrics(ans, item["ground_truth_answer"])
    judge = llm_judge(
        item["question"],
        item["ground_truth_answer"],
        item["ground_truth_answer"],   # GT used as context proxy (no retrieval)
        ans,
    )

    record.update({
        "base_generated":   ans,
        "base_precision":   lex["precision"],
        "base_recall":      lex["recall"],
        "base_f1":          lex["f1"],
        "base_bleu":        lex["bleu"],
        "base_rouge1":      lex["rouge1"],
        "base_rouge2":      lex["rouge2"],
        "base_rougeL":      lex["rougeL"],
        "base_faithfulness": judge["faithfulness"],
        "base_relevance":   judge["relevance"],
        "base_correctness": judge["correctness"],
    })
    _save()

print("\nPhase 1 complete.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 — Phase 2: Traditional RAG Evaluation
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("PHASE 2 — Traditional RAG")
print("=" * 60)

for item in tqdm(eval_dataset, desc="Traditional RAG"):
    record = _get(item["id"])
    if record is None:
        continue
    if record.get("trad_generated") not in (None, "", "nan") and \
       str(record.get("trad_generated")) != "nan":
        continue

    ans, context, docs = run_traditional_rag(item["question"])
    if ans == "ERROR":
        ans = ""

    lex   = compute_lexical_metrics(ans, item["ground_truth_answer"])
    cp    = compute_context_precision(docs, item["verbatim_context"])
    judge = llm_judge(item["question"], item["ground_truth_answer"], context, ans)

    record.update({
        "trad_generated":         ans,
        "trad_context_precision": cp,
        "trad_precision":         lex["precision"],
        "trad_recall":            lex["recall"],
        "trad_f1":                lex["f1"],
        "trad_bleu":              lex["bleu"],
        "trad_rouge1":            lex["rouge1"],
        "trad_rouge2":            lex["rouge2"],
        "trad_rougeL":            lex["rougeL"],
        "trad_faithfulness":      judge["faithfulness"],
        "trad_relevance":         judge["relevance"],
        "trad_correctness":       judge["correctness"],
    })
    _save()

print("\nPhase 2 complete.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12 — Phase 3: Advanced RAG Evaluation
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("PHASE 3 — Advanced RAG (Hybrid + Entity + Boost + Rerank)")
print("=" * 60)

for item in tqdm(eval_dataset, desc="Advanced RAG"):
    record = _get(item["id"])
    if record is None:
        continue
    if record.get("adv_generated") not in (None, "", "nan") and \
       str(record.get("adv_generated")) != "nan":
        continue

    ans, context, docs, ret_metrics, diag = run_advanced_rag(
        item["question"],
        verbatim_context=item.get("verbatim_context", ""),
    )
    if ans == "ERROR":
        ans = ""

    lex   = compute_lexical_metrics(ans, item["ground_truth_answer"])
    cp    = compute_context_precision(docs, item.get("verbatim_context", ""))
    judge = llm_judge(item["question"], item["ground_truth_answer"], context, ans)

    record.update({
        "adv_generated":         ans,
        "adv_context_precision": cp,
        "adv_precision":         lex["precision"],
        "adv_recall":            lex["recall"],
        "adv_f1":                lex["f1"],
        "adv_bleu":              lex["bleu"],
        "adv_rouge1":            lex["rouge1"],
        "adv_rouge2":            lex["rouge2"],
        "adv_rougeL":            lex["rougeL"],
        "adv_faithfulness":      judge["faithfulness"],
        "adv_relevance":         judge["relevance"],
        "adv_correctness":       judge["correctness"],
        "adv_recall_at_5":       ret_metrics["recall_at_5"],
        "adv_recall_at_10":      ret_metrics["recall_at_10"],
        "adv_hit_rate":          ret_metrics["hit_rate"],
        "adv_mrr":               ret_metrics["mrr"],
    })
    _save()

print("\nPhase 3 complete. Results saved to:", OUTPUT_CSV)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13 — Aggregated Results Table
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(OUTPUT_CSV)

METRIC_PAIRS = [
    ("Precision",         "base_precision",    "trad_precision",    "adv_precision"),
    ("Recall",            "base_recall",        "trad_recall",       "adv_recall"),
    ("F1-Score",          "base_f1",            "trad_f1",           "adv_f1"),
    ("BLEU",              "base_bleu",          "trad_bleu",         "adv_bleu"),
    ("ROUGE-1",           "base_rouge1",        "trad_rouge1",       "adv_rouge1"),
    ("ROUGE-2",           "base_rouge2",        "trad_rouge2",       "adv_rouge2"),
    ("ROUGE-L",           "base_rougeL",        "trad_rougeL",       "adv_rougeL"),
    ("Faithfulness",      "base_faithfulness",  "trad_faithfulness", "adv_faithfulness"),
    ("Relevance",         "base_relevance",     "trad_relevance",    "adv_relevance"),
    ("Correctness",       "base_correctness",   "trad_correctness",  "adv_correctness"),
    ("Context Precision", None,                 "trad_context_precision", "adv_context_precision"),
]

rows = []
for label, b_col, t_col, a_col in METRIC_PAIRS:
    b = df[b_col].dropna().mean() if b_col else np.nan
    t = df[t_col].dropna().mean() if t_col else np.nan
    a = df[a_col].dropna().mean() if a_col else np.nan
    abs_gain = a - b if (not np.isnan(a) and not np.isnan(b)) else np.nan
    rel_gain = (abs_gain / b * 100) if (not np.isnan(abs_gain) and b > 0) else np.nan
    rows.append({
        "Metric":                   label,
        "Base LLM":                 f"{b:.4f}" if not np.isnan(b) else "—",
        "Traditional RAG":          f"{t:.4f}" if not np.isnan(t) else "—",
        "Advanced RAG":             f"{a:.4f}" if not np.isnan(a) else "—",
        "Abs. Gain (Adv vs Base)":  f"{abs_gain:+.4f}" if not np.isnan(abs_gain) else "—",
        "Rel. Gain %":              f"{rel_gain:+.1f}%" if not np.isnan(rel_gain) else "—",
    })

summary_df = pd.DataFrame(rows)
print("\n" + "=" * 80)
print("COMPARATIVE EVALUATION RESULTS  (n=50)")
print("=" * 80)
print(summary_df.to_string(index=False))
print("=" * 80)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 14 — Statistical Significance Tests (Wilcoxon Signed-Rank)
# ─────────────────────────────────────────────────────────────────────────────

from scipy.stats import wilcoxon

KEY_METRICS = {
    "F1-Score":    ("base_f1",           "trad_f1",           "adv_f1"),
    "BLEU":        ("base_bleu",         "trad_bleu",         "adv_bleu"),
    "ROUGE-1":     ("base_rouge1",       "trad_rouge1",       "adv_rouge1"),
    "Correctness": ("base_correctness",  "trad_correctness",  "adv_correctness"),
    "Faithfulness":("base_faithfulness", "trad_faithfulness", "adv_faithfulness"),
}

stat_rows = []
for metric, (b_col, t_col, a_col) in KEY_METRICS.items():
    base = df[b_col].dropna().values
    trad = df[t_col].dropna().values
    adv  = df[a_col].dropna().values
    n    = min(len(base), len(trad), len(adv))
    base, trad, adv = base[:n], trad[:n], adv[:n]

    def _w(a, b, label):
        diff = a - b
        if np.all(diff == 0):
            return label, "—", "1.000", "no diff"
        try:
            stat, p = wilcoxon(diff, alternative="greater")
            sig = "sig." if p < 0.05 else "n.s."
            return label, f"{stat:.2f}", f"{p:.4f}", sig
        except Exception as e:
            return label, "—", "—", str(e)

    stat_rows.append(_w(trad, base, f"{metric}: Trad > Base"))
    stat_rows.append(_w(adv,  base, f"{metric}: Adv  > Base"))
    stat_rows.append(_w(adv,  trad, f"{metric}: Adv  > Trad"))

stat_df = pd.DataFrame(stat_rows, columns=["Comparison", "W-stat", "p-value", "Result"])
print("\n" + "=" * 70)
print("WILCOXON SIGNED-RANK TEST RESULTS")
print("=" * 70)
print(stat_df.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 15 — Per Question-Type Breakdown
# ─────────────────────────────────────────────────────────────────────────────

type_groups = df.groupby("question_type")

print("\nF1-Score by Question Type")
print("-" * 60)
for qtype, grp in type_groups:
    b = grp["base_f1"].mean()
    t = grp["trad_f1"].mean()
    a = grp["adv_f1"].mean()
    print(f"  {qtype:<30s}  Base:{b:.3f}  Trad:{t:.3f}  Adv:{a:.3f}  (n={len(grp)})")

print("\nROUGE-1 by Question Type")
print("-" * 60)
for qtype, grp in type_groups:
    b = grp["base_rouge1"].mean()
    t = grp["trad_rouge1"].mean()
    a = grp["adv_rouge1"].mean()
    print(f"  {qtype:<30s}  Base:{b:.3f}  Trad:{t:.3f}  Adv:{a:.3f}  (n={len(grp)})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 16 — Final CSV Export
# ─────────────────────────────────────────────────────────────────────────────

_save()
print(f"\nFinal results saved to: {OUTPUT_CSV}")
print(f"Rows: {len(df)}  |  Columns: {len(df.columns)}")
print("\nColumn list:")
for c in df.columns:
    print(f"  - {c}")

