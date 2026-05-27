# Graph RAG for EU Food Regulations

A Graph Retrieval-Augmented Generation (Graph RAG) system over EU food regulation documents, built on [LightRAG](https://github.com/HKUDS/LightRAG) with local LLMs served via [Ollama](https://ollama.com).

The system ingests EUR-Lex HTML documents into a knowledge graph, then answers natural-language questions with cited regulation sources. Graph RAG outperforms naive vector search on EU policy text because regulations frequently reference each other: making cross-document relationships explicit in a graph lets the retrieval step traverse them directly.

---

## Source Documents

Four EU food regulation HTML files from [EUR-Lex](https://eur-lex.europa.eu):

| Regulation | Title |
| --- | --- |
| [Reg. (EC) 178/2002](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32002R0178) | General Food Law — EFSA, food safety principles, traceability |
| [Reg. (EC) 1829/2003](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32003R1829) | Genetically modified food and feed |
| [Reg. (EC) 1925/2006](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32006R1925) | Addition of vitamins, minerals and other substances to foods |
| [Reg. (EC) 1331/2008](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32008R1331) | Common authorisation procedure for food additives, enzymes and flavourings |

HTML was chosen over PDF because EUR-Lex HTML preserves article boundaries, table structure and section hierarchy, yielding significantly cleaner entity extraction than PDF text extraction.

---

## Architecture

```text
food_regulation_html/
        │
        ▼  parse_eurlex_html()
        │  Strip scaffolding · convert headings/tables to plain text
        │
        ▼  LightRAG ingest  (llama3.1:8b, chunk=400tok, overlap=100tok)
        │  Chunk → extract entities & relationships → build knowledge graph
        │  Embeddings: all-MiniLM-L6-v2 (384-dim) on CPU
        │
        ▼
rag_storage/   .graphml knowledge graph · vector DB · reference index
        │
        ▼  query_index() — dual-level hybrid retrieval
        │
        ▼
Answer + formatted regulation citations
```

Two LightRAG instances share the same `rag_storage/` directory:

| Instance | Model | Context | Gleaning | Purpose |
| --- | --- | --- | --- | --- |
| Ingest | `llama3.1:8b` | 8 192 | 2 | Fast entity extraction |
| Query | `llama3.1:8b` / `llama3.3:70b` | 16 384 | 0 | High-quality answers |

Embeddings run on CPU via `sentence-transformers` to avoid GPU contention with the Ollama LLM process.

---

## Project Structure

```text
html_parse/
├── src/
│   ├── rag_engine.py        Core RAG engine (ingestion, querying, reference tracking)
│   ├── evaluate_ragas.py    RAGAS evaluation pipeline (CLI)
│   └── query.py             Entry point — runs a test query
├── food_regulation_html/    EUR-Lex HTML source documents
├── rag_storage/             LightRAG graph + vector DB (generated on first run)
├── results/                 Evaluation output JSON
├── ragas_dataset.json       Pre-built evaluation dataset (answers + contexts)
├── requirements.txt
└── .env                     API keys and model configuration
```

---

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) running locally or on a cluster node
- `llama3.1:8b` pulled: `ollama pull llama3.1:8b`
- Anthropic API key (for Claude-backed answer generation and RAGAS judge)

```bash
pip install -r requirements.txt
```

---

## Configuration

Edit `.env` in the project root:

```dotenv
ANTHROPIC_API_KEY=sk-ant-...
CLAUDE_MODEL=claude-haiku-4-5-20251001   # model for answers and RAGAS judge
RAGAS_MAX_WORKERS=4                       # parallel judge calls (use 1 on free tier)
RAGAS_MAX_TOKENS=4096                     # max tokens per Claude answer
```

Additional environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API endpoint |
| `INGEST_LLM_MODEL` | `llama3.1:8b` | LLM for entity extraction during ingestion |
| `QUERY_LLM_MODEL` | `llama3.1:8b` | LLM for answer generation |
| `INSERT_CONCURRENCY` | `2` | Parallel insert coroutines |
| `DOCUMENT_DIR` | `food_regulation_html/` | Source HTML directory |
| `SCRATCH_DIR` | project root | Base directory for `rag_storage/` (set on cluster) |
| `SHARD_SUFFIX` | _(empty)_ | Appended to `rag_storage` name for multi-shard SLURM jobs |

---

## Running

### 1. Ingest documents and run a test query

```bash
python src/query.py
```

On first run, this triggers document ingestion (builds the knowledge graph). Subsequent runs skip ingestion if all documents are already indexed.

### 2. Run the RAGAS evaluation

**Score a pre-built dataset — no Ollama needed, only `ANTHROPIC_API_KEY`:**

```bash
python src/evaluate_ragas.py --use-judge
```

`ragas_dataset.json` is auto-detected in the project root. This scores the stored answers with the Claude judge and writes results to `results/ragas_eval.json`.

**Build a fresh dataset from LightRAG, then score (requires Ollama + Claude):**

```bash
python src/evaluate_ragas.py --rebuild --answer-backend claude --use-judge
```

**Build and save dataset only — useful on the cluster before downloading:**

```bash
python src/evaluate_ragas.py --rebuild --answer-backend claude --skip-eval \
    --output ragas_dataset.json
```

Then transfer `ragas_dataset.json` locally and score:

```bash
python src/evaluate_ragas.py --from-dataset ragas_dataset.json --use-judge
```

Full CLI reference:

```text
--output PATH          Output JSON path (default: results/ragas_eval.json)
--questions-file PATH  Custom questions JSON (default: built-in 6 questions)
--query-mode           hybrid | local | global | naive  (default: hybrid)
--context-top-k INT    Retrieval depth (default: 10)
--answer-backend       lightrag | claude  (default: lightrag)
--use-judge            Enable LLM judge (Claude > Groq > Ollama fallback)
--skip-eval            Save dataset but skip RAGAS scoring
--from-dataset PATH    Load a pre-built dataset JSON instead of querying LightRAG
--rebuild              Force fresh LightRAG queries even if ragas_dataset.json exists
```

---

## RAGAS Evaluation Questions

Six questions written against Regulation (EC) No 178/2002 (General Food Law). Each is paired with a hand-written reference answer drawn directly from the regulation text. Ground truths and verbatim reference passages are stored in `DEFAULT_QUESTIONS` inside [src/evaluate_ragas.py](src/evaluate_ragas.py).

| # | Question | Article |
| --- | --- | --- |
| Q0 | According to Regulation (EC) No 178/2002, what is the legal definition of 'food'? List every category of substance or product that is explicitly excluded from this definition. | Art. 2 |
| Q1 | What is the European Food Safety Authority (EFSA) and what role does Regulation (EC) No 178/2002 assign to it? | Art. 22–36 |
| Q2 | What is the precautionary principle in EU food law as defined by Regulation (EC) No 178/2002, and under what conditions may it be applied? | Art. 7 |
| Q3 | What obligations does Regulation (EC) No 178/2002 place on food business operators regarding the traceability of food products? | Art. 18 |
| Q4 | What are the general principles of food law established by Regulation (EC) No 178/2002, and what objectives do they pursue? | Art. 5–10 |
| Q5 | According to Regulation (EC) No 178/2002, what makes a food 'unsafe', and what criteria must be considered when making that determination? | Art. 14 |

---

## Evaluation Results

Scored with RAGAS (judge: `claude-haiku-4-5`, answer backend: `claude-sonnet-4-5`):

| # | Question | Factual Corr. | Context Recall | Context Prec. |
| --- | --- | :---: | :---: | :---: |
| Q0 | Legal definition of *food* | 0.71 | 0.67 | 0.50 |
| Q1 | EFSA role | 0.44 | 0.33 | 0.00 |
| Q2 | Precautionary principle | 0.56 | 1.00 | 1.00 |
| Q3 | Traceability obligations | 0.60 | 0.67 | 0.50 |
| Q4 | General principles of food law | 0.62 | 1.00 | 1.00 |
| Q5 | What makes food *unsafe* | 0.89 | 0.50 | 0.50 |
| **Mean** | | **0.64** | **0.69** | **0.58** |

### Metric definitions

- **Factual Correctness (F1):** Decomposes both the generated answer and the ground truth into individual factual claims, then computes the F1 score of matched claims. Balances precision (no invented facts) and recall (all ground-truth facts covered).
- **Context Recall:** Does the retrieved context contain all the information needed to produce the ground-truth answer? Measures the retrieval engine, not the generator. A score of 1.0 means every fact in the reference answer can be found in the retrieved chunks.
- **Context Precision:** Of all retrieved chunks, what fraction was actually relevant to the question? A signal-to-noise ratio for retrieval. A score of 0.0 means the system retrieved material but none of it was on-topic.

### Key findings

- **Q2 and Q4** show perfect retrieval (CR=1.0, CP=1.0) with imperfect generation (FC<0.7), confirming a generation gap rather than a retrieval gap — the knowledge is in the graph but the LLM does not always extract all of it.
- **Q1** is the weakest because EFSA's mandate spans many articles; no single retrieved chunk is decisive, so Context Precision collapses to 0.0.
- **Q5** has the best Factual Correctness (0.89), because Article 14's criteria are narrow and concrete.
- Mean Factual Correctness of 0.64 is a legitimate proof-of-concept result; performance is noticeably better on narrow-scoped questions than on broad institutional ones.

---

## Hardware (original runs)

Ingestion and Ollama LLM inference were run on the **ULB Lyra cluster** (NVIDIA RTX A6000 Ada, 47 GB VRAM) via SLURM. RAGAS scoring runs locally with only `ANTHROPIC_API_KEY`.

---

## References

- Reg. (EC) 178/2002 — https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32002R0178
- Reg. (EC) 1829/2003 — https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32003R1829
- Reg. (EC) 1925/2006 — https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32006R1925
- Reg. (EC) 1331/2008 — https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32008R1331
- LightRAG (HKUST) — https://github.com/HKUDS/LightRAG
- RAGAS — https://docs.ragas.io
- Vaswani et al., *Attention is All You Need*, NeurIPS 2017 — https://arxiv.org/abs/1706.03762
- WiseFood Project — https://wisefood-project.eu/
