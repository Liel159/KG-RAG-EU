import os
import json
import logging
import sys
import re
import threading
import asyncio
from datetime import datetime, timezone
from dataclasses import dataclass, field

import numpy as np
import nest_asyncio

nest_asyncio.apply()

import ollama as _ollama_client

try:
    import lightrag.utils as _lightrag_utils
    _orig_limit_async = _lightrag_utils.limit_async_func_call

    def _patched_limit_async(max_size, waitting_time=300, **kwargs):
        # Enforce a floor of 300 s regardless of what the caller passes.
        return _orig_limit_async(max_size, max(float(waitting_time), 300.0), **kwargs)

    _lightrag_utils.limit_async_func_call = _patched_limit_async
except Exception as _patch_err:
    pass   # non-fatal: will log properly once logger is set up

from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete
from lightrag.utils import EmbeddingFunc
from llama_index.core import SimpleDirectoryReader

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger(__name__)
logger.info("LightRAG EmbeddingFunc timeout patched to >= 300 s.")

_SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)  # one level up from src/
SCRATCH_DIR   = os.getenv("SCRATCH_DIR", _PROJECT_ROOT)
_SHARD_SUFFIX = os.getenv("SHARD_SUFFIX", "")
WORKING_DIR   = os.path.join(SCRATCH_DIR, "rag_storage" + _SHARD_SUFFIX)
OLLAMA_HOST   = os.getenv("OLLAMA_HOST", "http://localhost:11434")
# DOCUMENT_DIR can be overridden via env var -- useful for switching corpora.
DOCUMENT_DIR  = os.getenv("DOCUMENT_DIR", os.path.join(_PROJECT_ROOT, "food_regulation_html"))
REFERENCE_INDEX_PATH = os.path.join(WORKING_DIR, "reference_index.json")

# Model used for document ingestion (entity extraction).
INGEST_LLM_MODEL = os.getenv("INGEST_LLM_MODEL", "llama3.1:8b")

# Model used for query answering.
QUERY_LLM_MODEL  = os.getenv("QUERY_LLM_MODEL", "llama3.1:8b")

# Parallel ainsert() coroutines within one process.
# Keep low on a local machine to avoid memory pressure.
INSERT_CONCURRENCY = int(os.getenv("INSERT_CONCURRENCY", "2"))

# File types handled natively by SimpleDirectoryReader (non-HTML)
_PLAIN_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}
# File types parsed by our EUR-Lex HTML parser
_HTML_EXTENSIONS  = {".html", ".htm"}

os.makedirs(WORKING_DIR, exist_ok=True)

_rag_ingest = None   # fast model, used during insert_documents()
_rag_query  = None   # big model, used during query_index() and retrieve_contexts()

# Extra guidance injected into LightRAG's entity extraction prompt via addon_params.
# This steers the LLM to recognise EU-specific entity types that the generic
# LightRAG prompt misses (E-numbers, CN codes, individual articles, Annexes,
# specific substances, quota volumes, scientific committees).
ENTITY_TYPES = [
    "REGULATION",    # e.g. Regulation (EC) No 1331/2008, Directive 2000/36/EC
    "ARTICLE",       # e.g. Article 3, Article 95(1)
    "ANNEX",         # e.g. Annex I, Annex II Part A
    "INSTITUTION",   # e.g. European Commission, EFSA, Council of the EU
    "PRODUCT",       # e.g. food additives, cocoa butter, poultry meat
    "SUBSTANCE",     # e.g. E 101 Riboflavin, tartrazine, ascorbic acid
    "CN_CODE",       # e.g. CN 0201, CN 0206 10 95
    "CONCEPT",       # e.g. tariff rate quota, maximum residue level
    "COUNTRY",       # e.g. France, third countries, Member States
    "COMMITTEE",     # e.g. Standing Committee on the Food Chain
    "PROCEDURE",     # e.g. comitology procedure, examination procedure
]

# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------

_EU_PATTERNS = [
    r"Regulation\s+\((?:EC|EU|EEC|EURATOM)\)\s+(?:No\s+)?[\d]+/[\d]+",
    r"Directive\s+[\d]{4}/[\d]+/(?:EC|EU|EEC)",
    r"Decision\s+[\d]{4}/[\d]+/(?:EC|EU|EEC)",
    r"3[\d]{4}[LRD][\d]{4}",
]
_EU_COMPILED = [re.compile(p, re.IGNORECASE) for p in _EU_PATTERNS]

SOURCE_HEADER_START = "=== DOCUMENT REFERENCE ==="
SOURCE_HEADER_END   = "=== END REFERENCE ==="


def extract_regulation_ids(text):
    seen = set()
    found = []
    for pattern in _EU_COMPILED:
        for m in pattern.finditer(text):
            val = m.group()
            if val not in seen:
                seen.add(val)
                found.append(val)
    return found


def extract_doc_metadata(file_name, content):
    reg_ids = extract_regulation_ids(file_name) or extract_regulation_ids(content[:500])
    return {
        "file_name": file_name,
        "regulation_ids": reg_ids,
        "primary_ref": reg_ids[0] if reg_ids else file_name,
        "indexed_at": datetime.now(timezone.utc).isoformat(),
    }


def build_source_header(metadata):
    lines = [
        SOURCE_HEADER_START,
        "File: " + metadata["file_name"],
        "Primary Reference: " + metadata["primary_ref"],
    ]
    extra = metadata["regulation_ids"][1:]
    if extra:
        lines.append("Related References: " + ", ".join(extra))
    lines.append(SOURCE_HEADER_END)
    return "\n".join(lines) + "\n\n"


def parse_source_header(text):
    if SOURCE_HEADER_START not in text:
        return None
    try:
        start = text.index(SOURCE_HEADER_START)
        end   = text.index(SOURCE_HEADER_END)
        block = text[start:end]
        meta = {}
        for line in block.splitlines():
            if line.startswith("File: "):
                meta["file_name"] = line[len("File: "):]
            elif line.startswith("Primary Reference: "):
                meta["primary_ref"] = line[len("Primary Reference: "):]
            elif line.startswith("Related References: "):
                meta["related"] = [r.strip() for r in line[len("Related References: "):].split(",")]
        return meta or None
    except (ValueError, KeyError):
        return None


# ------------------------------------------------------------------------------
# HTML parser for EUR-Lex documents
# ------------------------------------------------------------------------------

def parse_eurlex_html(file_path):
    """
    Extract clean, structured text from a EUR-Lex HTML file. uses BeatifulSoup.

    Handles both browser-saved EUR-Lex pages (EUR-Lex - XXXXX - EN.html)
    and Official Journal XML-derived files (L_XXXXXXEN.xml.html).

    pipeline:
      1. Remove all non-content scaffolding (nav, script, style, etc.)
      2. Convert headings to text markers so article structure survives chunking
      3. Convert tables to pipe-delimited rows so Annex data is readable prose
      4. Extract plain text with paragraph boundaries preserved
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise ImportError(
            "BeautifulSoup4 is required for HTML ingestion.\n"
            "Run: pip install beautifulsoup4 --break-system-packages"
        ) from exc

    with open(file_path, encoding="utf-8", errors="replace") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    # -- Remove non-content scaffolding ----------------------------------------
    for tag in soup(["script", "style", "nav", "header", "footer", "aside",
                     "noscript", "iframe", "form"]):
        tag.decompose()

    # EUR-Lex page-specific widgets (language bar, toolbar, breadcrumb, etc.)
    _REMOVE_IDS = {
        "language-bar", "doc-lang-bar", "toolbar", "breadcrumb",
        "document-toolbar", "pagination", "footer-wrapper",
    }
    _REMOVE_CLASSES = {
        "EurlexWrapper", "navbar", "breadcrumb", "doc-toolbar",
        "language-bar", "pagination", "alert", "cookie-banner",
        "skipLink", "header-wrapper",
    }
    for tag in soup.find_all(id=lambda i: i and i.lower() in _REMOVE_IDS):
        tag.decompose()
    for cls in _REMOVE_CLASSES:
        for tag in soup.find_all(
            class_=lambda c: c and cls.lower() in " ".join(c).lower()
        ):
            tag.decompose()

    # -- Find the main content area - specific to context --
    main = (
        soup.find("div", id="document-content")
        or soup.find("div", id="TexteOnly")          # OJ XML format
        or soup.find("div", class_="eli-main-title") # EUR-Lex modern format
        or soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )

    # -- Convert headings to labelled text markers -----------------------------
    # Keeps article numbers visible to the LLM after chunking.
    for tag in main.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
        text = tag.get_text(strip=True)
        if text:
            tag.replace_with("\n\n[" + text + "]\n")

    # -- Convert tables to pipe-delimited rows ---------------------------------
    # Annex tables in regulations carry important quota figures, CN codes, etc.
    # Preserving them as structured text lets the LLM extract cells correctly.
    for table in main.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if any(c.strip() for c in cells):
                rows.append(" | ".join(cells))
        if rows:
            table.replace_with("\n" + "\n".join(rows) + "\n")

    # -- Extract plain text ----------------------------------------------------
    text = main.get_text(separator="\n", strip=True)

    # Collapse runs of blank lines to at most two (preserve paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse intra-line whitespace
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


# ------------------------------------------------------------------------------
# ReferenceTracker -- persistent JSON sidecar
# ------------------------------------------------------------------------------

class ReferenceTracker:

    def __init__(self, path=REFERENCE_INDEX_PATH):
        self.path = path
        self._lock = threading.Lock()
        self._index = self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception as exc:
                logger.warning("ReferenceTracker: failed to load %s (%s) -- starting fresh.", self.path, exc)
        return {"documents": {}, "created_at": datetime.now(timezone.utc).isoformat()}

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._index, f, indent=2)

    def register(self, metadata):
        with self._lock:
            key = metadata["file_name"]
            if key not in self._index["documents"]:
                self._index["documents"][key] = metadata
                self._save()

    def lookup(self, file_name):
        return self._index["documents"].get(file_name)

    def all_documents(self):
        return list(self._index["documents"].values())

    def format_citations(self, refs):
        if not refs:
            return ""
        lines = ["\n\n---", "**References**"]
        seen = set()
        for i, ref in enumerate(refs, 1):
            key = ref.get("primary_ref", ref.get("file_name", ""))
            if key in seen:
                continue
            seen.add(key)
            line = str(i) + ". **" + ref.get("primary_ref", ref.get("file_name", "Unknown")) + "**"
            fn = ref.get("file_name", "")
            if fn and fn != ref.get("primary_ref", ""):
                line += " (source file: `" + fn + "`)"
            related = ref.get("related") or ref.get("regulation_ids", [])[1:]
            if related:
                line += " -- also cited: " + ", ".join(related)
            lines.append(line)
        return "\n".join(lines)


_ref_tracker = None


def get_ref_tracker():
    global _ref_tracker
    if _ref_tracker is None:
        _ref_tracker = ReferenceTracker()
    return _ref_tracker


# ------------------------------------------------------------------------------
# QueryResult
# ------------------------------------------------------------------------------

@dataclass
class QueryResult:
    answer: str
    references: list = field(default_factory=list)
    formatted_references: str = ""

    def __str__(self):
        return self.answer + self.formatted_references

    def __repr__(self):
        return "QueryResult(answer=" + repr(self.answer[:60]) + "..., refs=" + str(len(self.references)) + ")"


# ------------------------------------------------------------------------------
# Async helper
# ------------------------------------------------------------------------------

def _run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    return loop.run_until_complete(coro)


# ------------------------------------------------------------------------------
# LightRAG instance
# ------------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# CPU-based sentence-transformers embedding model
#
# Why not Ollama for embeddings:
#   Ollama serves the LLM on the GPU. During ingestion, LightRAG fires
#   embedding calls concurrently with LLM entity-extraction calls (crashes on the clusters). Both
#   compete for GPU memory, embedding calls can exceed 60 s under contention,
#   and LightRAG's internal worker-queue timeout fires.
#
# Solution: run embeddings on CPU via sentence-transformers.
#   - all-MiniLM-L6-v2: 384-dim, ~22 MB weights, no custom trust_remote_code
#   - Completely decoupled from the Ollama/GPU LLM process
#   - No HTTP overhead, no timeout risk
#   - Model is cached in $HF_HOME (set to $GLOBALSCRATCH in SLURM scripts)
# ---------------------------------------------------------------------------

_embed_model = None
_embed_model_lock = threading.Lock()


def _get_embed_model():
    """Lazy-load the sentence-transformers model (thread-safe)."""
    global _embed_model
    if _embed_model is not None:
        return _embed_model
    with _embed_model_lock:
        if _embed_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for CPU embeddings.\n"
                    "Run: pip install sentence-transformers --break-system-packages"
                ) from exc
            hf_home = os.getenv("HF_HOME", os.path.join(_SCRIPT_DIR, "hf_cache"))
            os.makedirs(hf_home, exist_ok=True)
            # all-MiniLM-L6-v2: 384-dim, ~22 MB weights, standard sentence-transformers
            # model with no custom code.  Loads in <1 s on CPU, uses ~200 MB RAM
            # (vs ~1.5 GB for bge-base + PyTorch overhead), eliminating OOM risk
            # on nodes where GPU memory is already occupied by the Ollama LLM.
            logger.info("Loading all-MiniLM-L6-v2 on CPU (cache: %s) ...", hf_home)
            _embed_model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu",
                cache_folder=hf_home,
            )
            logger.info("Embedding model ready (dim=384).")
    return _embed_model


def _make_rag_instance(llm_model, num_ctx, entity_extract_max_gleaning, working_dir):
    """
    Build a LightRAG instance.

    Two instances are used in practice:
      - ingest: fast 8B model, low ctx, gleaning=2
      - query:  big 70B model, high ctx for long-form answers

    Both share the same working_dir so queries can read the graph built
    by the ingest instance.
    Embeddings always use the CPU sentence-transformers model.
    """
    async def fixed_embed(texts):
        """
        CPU embeddings via sentence-transformers.
        Runs in a thread executor so the async event loop is not blocked.
        """
        model = _get_embed_model()
        loop  = asyncio.get_running_loop()
        embs  = await loop.run_in_executor(
            None,
            lambda: model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=16,   # smaller batches = more predictable latency on CPU
            ),
        )
        return np.array(embs)

    rag = LightRAG(
        working_dir=working_dir,
        llm_model_func=ollama_model_complete,
        llm_model_name=llm_model,
        llm_model_kwargs={
            "host": OLLAMA_HOST,
            "options": {"num_ctx": num_ctx, "temperature": 0.1, "num_thread": os.cpu_count() or 4},
        },
        # 400-token chunks balance entity density vs LLM context budget.
        chunk_token_size=400,
        chunk_overlap_token_size=100,
        entity_extract_max_gleaning=entity_extract_max_gleaning,
        # EU-specific entity types so the extraction LLM knows to look for
        # E-numbers, CN codes, individual Articles, Annexes, Committees, etc.
        addon_params={"entity_types": ENTITY_TYPES},
        embedding_func=EmbeddingFunc(
            embedding_dim=384,   # all-MiniLM-L6-v2 output dim
            max_token_size=512,
            func=fixed_embed,
        ),
    )
    _run_async(rag.initialize_storages())
    return rag


def get_ingest_rag():
    """
    Fast instance for document ingestion (entity extraction).
    Uses INGEST_LLM_MODEL (default llama3.1:8b) -- ~8x faster than 70B,
    sufficient quality for graph construction.
    Gleaning=2: passes 3-5 have very diminishing returns and triple runtime.
    """
    global _rag_ingest
    if _rag_ingest is None:
        logger.info("Ingest LLM: %s (ctx=8192, gleaning=2)", INGEST_LLM_MODEL)
        _rag_ingest = _make_rag_instance(
            llm_model=INGEST_LLM_MODEL,
            num_ctx=8192,
            entity_extract_max_gleaning=2,
            working_dir=WORKING_DIR,
        )
    return _rag_ingest


def get_query_rag():
    """
    High-quality instance for query answering.
    Uses QUERY_LLM_MODEL (default llama3.1:8b, override via env var) with a
    larger context window so it can synthesise answers across many retrieved chunks.
    """
    global _rag_query
    if _rag_query is None:
        logger.info("Query LLM: %s (ctx=16384)", QUERY_LLM_MODEL)
        _rag_query = _make_rag_instance(
            llm_model=QUERY_LLM_MODEL,
            num_ctx=16384,
            entity_extract_max_gleaning=0,  # unused during queries; 0 avoids wasted gleaning passes
            working_dir=WORKING_DIR,
        )
    return _rag_query


def get_rag_instance():
    """Backward-compatible alias -- returns the query instance."""
    return get_query_rag()


# ------------------------------------------------------------------------------
# Text helpers
# ------------------------------------------------------------------------------

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    return text.strip()


def _all_files_indexed():
    """
    Return True only when:
      - the LightRAG graph file exists, AND
      - every ingestible file in DOCUMENT_DIR is already registered in the
        reference tracker (i.e. no new files have been added since last run).

    This allows dropping new HTML or PDF files into DOCUMENT_DIR and re-running
    ingest without rebuilding the whole graph from scratch -- LightRAG deduplicates
    already-inserted content internally via file hash.
    """
    graph_file = os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml")
    if not os.path.exists(graph_file):
        return False

    tracker    = get_ref_tracker()
    registered = {m["file_name"] for m in tracker.all_documents()}

    for root, _, files in os.walk(DOCUMENT_DIR):
        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if ext in _HTML_EXTENSIONS | _PLAIN_EXTENSIONS:
                if fn not in registered:
                    logger.info("New unregistered file detected: %s", fn)
                    return False
    return True


# ------------------------------------------------------------------------------
# Ingestion
# ------------------------------------------------------------------------------

async def _insert_all(rag, items):
    # items: list of (content, file_name) tuples.
    # Passing file_name via file_paths= ensures LightRAG writes the correct
    # file_path attribute on every graph node instead of 'unknown_source'.
    semaphore = asyncio.Semaphore(INSERT_CONCURRENCY)
    failures  = []

    async def _insert_one(content, file_name):
        async with semaphore:
            try:
                await rag.ainsert(content, file_paths=file_name)
            except TypeError:
                # Older LightRAG builds without file_paths support
                await rag.ainsert(content)
            except Exception as e:
                logger.error("Failed to insert %s: %s", file_name, e)
                failures.append(file_name)

    tasks = [_insert_one(c, fp) for c, fp in items if c]
    logger.info("Inserting %d documents (concurrency=%d)...", len(tasks), INSERT_CONCURRENCY)
    await asyncio.gather(*tasks)

    if failures:
        raise RuntimeError(
            f"{len(failures)}/{len(tasks)} documents failed to insert: "
            + ", ".join(failures)
        )


def _collect_files(document_dir):
    """
    Walk document_dir and return:
      html_files  -- [(file_name, full_path), ...]  for .html / .htm
      other_paths -- [full_path, ...]               for PDFs, txt, etc.
    Files are sorted so sharding is deterministic across runs.
    """
    html_files, other_paths = [], []
    for root, _, files in os.walk(document_dir):
        for fn in sorted(files):
            full = os.path.join(root, fn)
            ext  = os.path.splitext(fn)[1].lower()
            if ext in _HTML_EXTENSIONS:
                html_files.append((fn, full))
            elif ext in _PLAIN_EXTENSIONS:
                other_paths.append(full)
    return html_files, other_paths


def insert_documents(shard=None, total_shards=None):
    if _all_files_indexed():
        logger.info("All documents already indexed at %s, skipping.", WORKING_DIR)
        return

    rag     = get_ingest_rag()
    tracker = get_ref_tracker()

    html_files, other_paths = _collect_files(DOCUMENT_DIR)
    all_items = []  # [(content_with_header, file_name)]

    # -- Parse HTML files with the EUR-Lex-aware parser -----------------------
    # Note: collect (content, file_name, meta) triples; do NOT register in the
    # tracker yet -- registration happens after sharding so each shard's
    # reference_index.json only contains its own documents.  This prevents
    # _all_files_indexed() from falsely skipping a failed shard on retry.
    for file_name, full_path in html_files:
        try:
            raw = parse_eurlex_html(full_path)
        except Exception as exc:
            logger.warning("HTML parse failed for %s: %s", file_name, exc)
            continue
        if not raw.strip():
            logger.warning("Empty content from %s, skipping.", file_name)
            continue
        meta = extract_doc_metadata(file_name, raw)
        logger.info("  HTML  %-60s -> %s", file_name, meta["primary_ref"])
        all_items.append((build_source_header(meta) + raw, file_name, meta))

    # -- Parse non-HTML files with SimpleDirectoryReader ----------------------
    if other_paths:
        reader = SimpleDirectoryReader(input_files=other_paths)
        for doc in reader.load_data():
            file_name   = doc.metadata.get("file_name", "unknown")
            raw_content = clean_text(doc.get_content())
            meta        = extract_doc_metadata(file_name, raw_content)
            logger.info("  File  %-60s -> %s", file_name, meta["primary_ref"])
            all_items.append((build_source_header(meta) + raw_content, file_name, meta))

    # -- Apply sharding BEFORE registering ------------------------------------
    if shard is not None and total_shards is not None:
        all_items = all_items[shard::total_shards]
        logger.info("[Shard %d/%d] %d items to insert.", shard, total_shards, len(all_items))
    else:
        logger.info("Processing %d items total.", len(all_items))

    # Register only this shard's documents.
    for _, _, meta in all_items:
        tracker.register(meta)
    all_items = [(content, file_name) for content, file_name, _ in all_items]

    _run_async(_insert_all(rag, all_items))
    logger.info("Document insertion complete.")


# ------------------------------------------------------------------------------
# Reference extraction from retrieved contexts
# ------------------------------------------------------------------------------

def _refs_from_context(context_text):
    tracker = get_ref_tracker()
    refs = []
    seen_keys = set()

    def _add(meta):
        key = meta.get("primary_ref", meta.get("file_name", ""))
        if key and key not in seen_keys:
            seen_keys.add(key)
            refs.append(meta)

    for chunk in re.split(r"(?=" + re.escape(SOURCE_HEADER_START) + r")", context_text):
        parsed = parse_source_header(chunk)
        if parsed:
            full = tracker.lookup(parsed.get("file_name", "")) or parsed
            _add(full)

    for reg_id in extract_regulation_ids(context_text):
        for doc in tracker.all_documents():
            if reg_id in doc.get("regulation_ids", []):
                _add(doc)
                break

    return refs


# ------------------------------------------------------------------------------
# Query API
# ------------------------------------------------------------------------------

def query_index(prompt, mode="hybrid", with_references=True):
    rag     = get_rag_instance()
    tracker = get_ref_tracker()

    answer = _run_async(
        rag.aquery(prompt, param=QueryParam(mode=mode, top_k=20, chunk_top_k=10, enable_rerank=False))
    )

    refs = []

    if with_references:
        try:
            context_text = _run_async(
                rag.aquery(
                    prompt,
                    param=QueryParam(mode="naive", top_k=30, chunk_top_k=30, only_need_context=True, enable_rerank=False),
                )
            )
            refs = _refs_from_context(context_text)
        except Exception as e:
            logger.warning("Context retrieval for references failed: %s", e)

        if not refs:
            for reg_id in extract_regulation_ids(answer):
                for doc in tracker.all_documents():
                    if reg_id in doc.get("regulation_ids", []):
                        refs.append(doc)
                        break

    formatted = tracker.format_citations(refs)
    return QueryResult(answer=answer, references=refs, formatted_references=formatted)


def retrieve_contexts(prompt, mode="naive", top_k=30):
    rag = get_rag_instance()
    try:
        return _run_async(
            rag.aquery(
                prompt,
                param=QueryParam(mode=mode, top_k=top_k, chunk_top_k=top_k, only_need_context=True, enable_rerank=False),
            )
        )
    except Exception as e:
        logger.warning("retrieve_contexts failed: %s", e)
        return ""