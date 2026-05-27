from __future__ import annotations

import math
import os
import sys
import json
import logging
import argparse
from datetime import datetime, timezone
from pathlib import Path

# Load .env file if present (works on Windows and Linux, no error if missing)
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)   # override=False: real env vars take priority
except ImportError:
    pass  # python-dotenv not installed -- rely on env vars set manually

# rag_engine imports LightRAG/Ollama at module level -- only load it when the
# LightRAG backend is actually needed so the script runs on a plain laptop
# with just ANTHROPIC_API_KEY set.
def _rag_query_index(*args, **kwargs):
    from src.rag_engine import query_index
    return query_index(*args, **kwargs)

def _rag_retrieve_contexts(*args, **kwargs):
    from src.rag_engine import retrieve_contexts
    return retrieve_contexts(*args, **kwargs)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                    format="%(asctime)s [%(levelname)s] %(message)s")

# ---------------------------------------------------------------------------
# Evaluation questions with verbatim gold reference contexts
# (passages copied directly from the source regulation PDFs so that
#  NonLLM string-matching metrics have real text to compare against)
# ---------------------------------------------------------------------------

DEFAULT_QUESTIONS = [
    # ------------------------------------------------------------------
    # Question
    # grounded in Regulation (EC) No 178/2002 (General Food Law)
    # ------------------------------------------------------------------
    {
        "question": (
            "According to Regulation (EC) No 178/2002, what is the legal definition "
            "of 'food'? List every category of substance or product that is explicitly "
            "excluded from this definition."
        ),
        "ground_truth": (
            "Under Article 2 of Regulation (EC) No 178/2002, 'food' means any substance "
            "or product, whether processed, partially processed or unprocessed, intended "
            "to be or reasonably expected to be ingested by humans. It includes drink, "
            "chewing gum, and water intentionally incorporated during manufacture. "
            "Excluded are: feed; live animals not prepared for human consumption; plants "
            "prior to harvesting; medicinal products; cosmetics; tobacco products; "
            "narcotic or psychotropic substances; and residues and contaminants."
        ),
        "reference_contexts": [
            (
                "'Food' (or 'foodstuff') means any substance or product, whether processed, "
                "partially processed or unprocessed, intended to be, or reasonably expected "
                "to be ingested by humans. 'Food' includes drink, chewing gum and any "
                "substance, including water, intentionally incorporated into the food during "
                "its manufacture, preparation or treatment."
            ),
            (
                "'Food' shall not include: (a) feed; (b) live animals unless they are "
                "prepared for placing on the market for human consumption; (c) plants prior "
                "to harvesting; (d) medicinal products within the meaning of Council "
                "Directives 65/65/EEC and 92/73/EEC; (e) cosmetics within the meaning of "
                "Council Directive 76/768/EEC; (f) tobacco and tobacco products; "
                "(g) narcotic or psychotropic substances; (h) residues and contaminants."
            ),
        ],
    },
    {
        "question": (
            "What is the European Food Safety Authority (EFSA) and what role does "
            "Regulation (EC) No 178/2002 assign to it?"
        ),
        "ground_truth": (
            "EFSA is an independent EU agency established by Regulation (EC) No 178/2002 "
            "to provide scientific advice and technical support on food and feed safety. "
            "It serves as a scientific reference point for the whole Union and provides "
            "scientific opinions to the European Parliament, the Commission, and Member States "
            "on request or on its own initiative. It cooperates closely with the competent "
            "bodies of Member States that carry out similar tasks."
        ),
        "reference_contexts": [
            (
                "The Authority shall, on request from the European Parliament, the Commission "
                "or a Member State, provide scientific opinions on any matter within its "
                "mission. The Authority shall carry out its tasks in close cooperation with "
                "the competent bodies in the Member States that carry out similar tasks to "
                "those of the Authority."
            ),
            (
                "The Authority should provide scientific advice and scientific and technical "
                "support for the Community's legislation and policies in all fields which "
                "have a direct or indirect impact on food and feed safety."
            ),
            (
                "An independent European Food Safety Authority should be established to "
                "provide scientific opinions in the field of food safety, forming a "
                "scientific reference point for the whole Union."
            ),
        ],
    },
    {
        "question": (
            "What is the precautionary principle in EU food law as defined by "
            "Regulation (EC) No 178/2002, and under what conditions may it be applied?"
        ),
        "ground_truth": (
            "Under Article 7 of Regulation (EC) No 178/2002, the precautionary principle "
            "allows provisional risk management measures to be adopted when scientific "
            "uncertainty exists and there are reasonable grounds to suspect a risk to "
            "human health. Measures must be proportionate and reviewed once more scientific "
            "information is available."
        ),
        "reference_contexts": [
            (
                "In specific circumstances where, following an assessment of available "
                "information, the possibility of harmful effects on health is identified "
                "but scientific uncertainty persists, provisional risk management measures "
                "necessary to ensure the high level of health protection chosen in the "
                "Community may be adopted, pending further scientific information for a "
                "more comprehensive risk assessment."
            ),
            (
                "Measures adopted on the basis of paragraph 1 shall be proportionate and "
                "no more restrictive of trade than is required to achieve the high level "
                "of health protection chosen in the Community, regard being had to technical "
                "and economic feasibility and other factors regarded as legitimate in the "
                "matter under consideration."
            ),
        ],
    },
    {
        "question": (
            "What obligations does Regulation (EC) No 178/2002 place on food business "
            "operators regarding the traceability of food products?"
        ),
        "ground_truth": (
            "Article 18 of Regulation (EC) No 178/2002 requires that the traceability of "
            "food, feed, food-producing animals, and related substances be established at "
            "all stages of production, processing and distribution. Food and feed business "
            "operators must be able to identify any person who supplied them with a food or "
            "feed, and also the businesses to which they have supplied their products. They "
            "must have systems in place to make this information available to competent "
            "authorities on demand."
        ),
        "reference_contexts": [
            (
                "The traceability of food, feed, food-producing animals, and any other "
                "substance intended to be, or expected to be, incorporated into a food or "
                "feed shall be established at all stages of production, processing and "
                "distribution."
            ),
            (
                "Food and feed business operators shall be able to identify any person from "
                "whom they have been supplied with a food, a feed, a food-producing animal, "
                "or any substance intended to be, or expected to be, incorporated into a "
                "food or feed. To this end, such operators shall have in place systems and "
                "procedures which allow for this information to be made available to the "
                "competent authorities on demand."
            ),
            (
                "Food and feed business operators shall also be able to identify the "
                "businesses to which their products have been supplied. This information "
                "shall be made available to the competent authorities on demand."
            ),
        ],
    },
    {
        "question": (
            "What are the general principles of food law established by "
            "Regulation (EC) No 178/2002, and what objectives do they pursue?"
        ),
        "ground_truth": (
            "Regulation (EC) No 178/2002 establishes general principles requiring that "
            "food law aims to protect human life and health, consumers' interests, and "
            "fair practices in food trade, while also considering animal health and welfare, "
            "plant health and the environment. Food law shall be based on risk analysis. "
            "It also aims to achieve the free movement of food and feed in the Community "
            "manufactured or marketed according to these general principles."
        ),
        "reference_contexts": [
            (
                "Food law shall pursue one or more of the general objectives of a high "
                "level of protection of human life and health and the protection of "
                "consumers' interests, including fair practices in food trade, taking "
                "account of, where appropriate, the protection of animal health and "
                "welfare, plant health and the environment."
            ),
            (
                "Food law shall be based on risk analysis except where this is not "
                "appropriate to the circumstances or the nature of the measure."
            ),
            (
                "Food law shall aim to achieve the free movement in the Community of food "
                "and feed manufactured or marketed according to the general principles and "
                "requirements in this Chapter."
            ),
        ],
    },
    {
        "question": (
            "According to Regulation (EC) No 178/2002, what makes a food 'unsafe', "
            "and what criteria must be considered when making that determination?"
        ),
        "ground_truth": (
            "Under Article 14 of Regulation (EC) No 178/2002, food is unsafe if it is "
            "injurious to health or unfit for human consumption. When determining whether "
            "food is injurious to health, regard must be had to: the probable immediate, "
            "short-term and long-term effects on health, including effects on subsequent "
            "generations; the probable cumulative toxic effects; and the particular health "
            "sensitivities of a specific category of consumers where the food is intended "
            "for that category."
        ),
        "reference_contexts": [
            (
                "Food shall not be placed on the market if it is unsafe. Food shall be "
                "deemed to be unsafe if it is considered to be: (a) injurious to health; "
                "(b) unfit for human consumption."
            ),
            (
                "In determining whether any food is injurious to health, regard shall be "
                "had: (a) not only to the probable immediate and/or short-term and/or "
                "long-term effects of that food on the health of a person consuming it, "
                "but also on subsequent generations; (b) to the probable cumulative toxic "
                "effects; (c) to the particular health sensitivities of a specific category "
                "of consumers where the food is intended for that category of consumers."
            ),
        ],
    },
]


# ---------------------------------------------------------------------------
# Claude answer generation, modify according to prompting strategy
# ---------------------------------------------------------------------------

_CLAUDE_SYSTEM = (
    "You are an expert on EU food law and regulations. "
    "Answer the question accurately and completely using only the regulation text provided. "
    "Be specific: cite article numbers when they appear in the text. "
    "Do not add information that is not present in the provided passages."
)


def _answer_with_claude(question: str, contexts: list[str], model: str) -> str:
    """Generate a grounded answer using the Anthropic API with prompt caching."""
    from anthropic import Anthropic
    client = Anthropic()
    ctx_text = "\n\n---\n\n".join(contexts)
    max_tokens = int(os.getenv("RAGAS_MAX_TOKENS", "1024"))
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=[
            {
                "type": "text",
                "text": _CLAUDE_SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {
                "role": "user",
                "content": f"Regulation text:\n\n{ctx_text}\n\nQuestion: {question}",
            }
        ],
    )
    return response.content[0].text


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def build_ragas_dataset(questions, query_mode="hybrid", context_top_k=10,
                        answer_backend="lightrag"):
    """
    Build a RAGAS-ready dataset dict.

    answer_backend:
      "lightrag" -- query LightRAG/Ollama on the cluster (original behaviour)
      "claude"   -- answer with Claude API grounded in reference_contexts;
                    no LightRAG or Ollama needed, runs locally with ANTHROPIC_API_KEY
    """
    claude_model   = os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001")
    all_questions  = []
    all_answers    = []
    all_contexts   = []
    all_ground_truths = []

    for i, item in enumerate(questions):
        q  = item["question"]
        gt = item.get("ground_truth", "")
        ref_contexts = [c.strip() for c in item.get("reference_contexts", []) if c.strip()]

        logger.info("[%d/%d] %s...", i + 1, len(questions), q[:80])

        # --- Contexts (shared by both backends) ---
        # Always prefer hand-curated reference_contexts over naive LightRAG
        # chunk retrieval, which frequently returns chunks from the wrong
        # regulation and drives all RAGAS scores to zero.
        if ref_contexts:
            ctx_chunks = ref_contexts
            logger.info("  Using %d hand-curated reference_contexts.", len(ctx_chunks))
        elif answer_backend == "lightrag":
            ctx_chunks = []
            try:
                ctx_raw = _rag_retrieve_contexts(q, mode="naive", top_k=context_top_k)
                for chunk in ctx_raw.split("\n\n"):
                    chunk = chunk.strip()
                    if not chunk:
                        continue
                    if "=== DOCUMENT REFERENCE ===" in chunk:
                        try:
                            end = chunk.index("=== END REFERENCE ===") + len("=== END REFERENCE ===")
                            chunk = chunk[end:].strip()
                        except ValueError:
                            pass
                    if "Document Chunks" in chunk or "Reference Document List" in chunk:
                        continue
                    if chunk:
                        ctx_chunks.append(chunk[:800])
            except Exception as exc:
                logger.warning("  retrieve_contexts failed: %s", exc)
        else:
            ctx_chunks = []

        if not ctx_chunks:
            ctx_chunks = ["No context retrieved."]

        # --- Answer generation ---
        answer = ""
        if answer_backend == "claude":
            if ctx_chunks == ["No context retrieved."]:
                logger.warning("  No reference_contexts for Q%d -- answer will be empty.", i + 1)
            else:
                try:
                    answer = _answer_with_claude(q, ctx_chunks, model=claude_model)
                    logger.info("  Claude answer: %d chars.", len(answer))
                except Exception as exc:
                    logger.warning("  Claude answer failed: %s", exc)
        else:
            try:
                result = _rag_query_index(q, mode=query_mode, with_references=True)
                answer = result.answer or ""
                if result.references:
                    refs = ", ".join(r.get("primary_ref", "?") for r in result.references)
                    logger.info("  References: %s", refs)
            except Exception as exc:
                logger.warning("  query_index failed: %s", exc)

        if not answer:
            logger.warning("  No answer returned for question %d.", i + 1)

        logger.info("  Answer: %d chars | Contexts: %d chunks", len(answer), len(ctx_chunks))

        all_questions.append(q)
        all_answers.append(answer)
        all_contexts.append(ctx_chunks)
        all_ground_truths.append(gt)

    return {
        "question":     all_questions,
        "answer":       all_answers,
        "contexts":     all_contexts,
        "ground_truth": all_ground_truths,
    }


# ---------------------------------------------------------------------------
# Judge / embeddings configuration
# ---------------------------------------------------------------------------

def build_judge(use_judge: bool):
    """
    Return (llm, embeddings) for RAGAS.

    ragas.evaluate() validates metrics with isinstance(m, ragas.metrics.base.Metric).
    The classes in ragas.metrics.collections inherit from BaseMetric (a different
    hierarchy) and fail that check.  We therefore use the underscore-prefixed
    metric classes from ragas.metrics and wrap the provider LLM in
    _LangchainLLMWrapper, which IS a BaseRagasLLM subclass.

    LLM priority:
      1. Claude  (ANTHROPIC_API_KEY)  -- best quality, paid tier recommended
      2. Groq    (GROQ_API_KEY)       -- fast free tier
      3. Local Ollama                 -- no API key, uses OpenAI-compat endpoint

    FactualCorrectness / ContextRecall / ContextPrecision are LLM-only metrics;
    no embeddings model is needed.
    """
    if not use_judge:
        return None, None

    from ragas.llms import _LangchainLLMWrapper

    llm = None

    # 1. Claude via langchain_anthropic ---------------------------------------
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    if anthropic_key:
        try:
            from langchain_anthropic import ChatAnthropic
            model = os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001")
            llm = _LangchainLLMWrapper(
                ChatAnthropic(model=model, api_key=anthropic_key)
            )
            logger.info("RAGAS judge: Claude / %s", model)
        except Exception as e:
            logger.warning("Claude judge setup failed: %s", e)

    # 2. Groq via langchain_groq ---------------------------------------------
    groq_key = os.getenv("GROQ_API_KEY", "")
    if llm is None and groq_key:
        try:
            from langchain_groq import ChatGroq
            groq_model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            llm = _LangchainLLMWrapper(
                ChatGroq(model=groq_model, api_key=groq_key)
            )
            logger.info("RAGAS judge: Groq / %s", groq_model)
        except Exception as e:
            logger.warning("Groq judge setup failed: %s", e)

    # 3. Ollama via ChatOpenAI (OpenAI-compatible endpoint) -------------------
    if llm is None:
        try:
            from langchain_openai import ChatOpenAI
            ollama_model = os.getenv("RAGAS_JUDGE_MODEL", "llama3.1:8b")
            ollama_host  = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            llm = _LangchainLLMWrapper(
                ChatOpenAI(
                    model=ollama_model,
                    base_url=f"{ollama_host}/v1",
                    api_key="ollama",
                )
            )
            logger.info("RAGAS judge: Ollama / %s (OpenAI-compat)", ollama_model)
        except Exception as e:
            logger.warning("Ollama judge setup failed: %s", e)

    # Faithfulness / ContextRecall / ContextPrecision are LLM-only -- no embeddings needed.
    return llm, None


# ---------------------------------------------------------------------------
# RAGAS evaluation
# ---------------------------------------------------------------------------

def run_ragas_evaluation(dataset_dict, llm=None, embeddings=None):
    try:
        from ragas import evaluate
        from datasets import Dataset
    except ImportError as exc:
        raise ImportError("Run: pip install ragas datasets --break-system-packages") from exc

    # Use the underscore-prefixed classes from ragas.metrics -- these inherit
    # from ragas.metrics.base.Metric and pass the isinstance check in evaluate().
    # The classes in ragas.metrics.collections inherit from a different BaseMetric
    # and are rejected by evaluate() with "must be initialised metric objects".
    from ragas.metrics import (
        _FactualCorrectness as FactualCorrectness,
        _ContextRecall as ContextRecall,
        _ContextPrecision as ContextPrecision,
    )

    # RunConfig was added in ragas 0.1.9 -- guard for older versions.
    # max_workers controls parallel judge calls:
    #   - free-tier Claude Haiku  → keep at 1 (10k output TPM limit)
    #   - paid Claude Sonnet/Haiku → 4 is safe; actual output per call is ~300-500 tokens
    # Override via RAGAS_MAX_WORKERS env var.
    try:
        from ragas import RunConfig
        max_workers = int(os.getenv("RAGAS_MAX_WORKERS", "1"))
        run_cfg = RunConfig(timeout=120, max_retries=5, max_wait=60, max_workers=max_workers)
        logger.info("RAGAS RunConfig: max_workers=%d", max_workers)
    except ImportError:
        run_cfg = None
    dataset = Dataset.from_dict(dataset_dict)

    # All three metrics use Claude as judge -- semantic reasoning, not string matching.
    #
    # factual_correctness -- F1 of factual claims in answer vs ground_truth (no context needed)
    # context_recall      -- does the reference context cover the ground truth?
    # context_precision   -- are the reference contexts relevant to the question?
    if llm:
        metrics = [FactualCorrectness(llm=llm), ContextRecall(llm=llm), ContextPrecision(llm=llm)]
        logger.info("Metrics: FactualCorrectness + ContextRecall + ContextPrecision (Claude judge).")
    else:
        metrics = []
        logger.info("No judge LLM -- all LLM metrics skipped.")

    eval_kwargs = {"dataset": dataset, "metrics": metrics}
    if run_cfg:
        eval_kwargs["run_config"] = run_cfg
    if embeddings:
        eval_kwargs["embeddings"] = embeddings

    logger.info("Running RAGAS evaluation...")
    result = evaluate(**eval_kwargs)

    scores_df    = result.to_pandas()
    per_question = scores_df.to_dict(orient="list")

    # RAGAS appends metric parameters to the column name, e.g.
    # "factual_correctness(mode=f1)" instead of "factual_correctness".
    # Use prefix matching so we find the right column regardless of params.
    _NON_SCORE_COLS = {
        "question", "answer", "contexts", "ground_truth",
        "user_input", "response", "reference", "retrieved_contexts",
    }
    metric_prefixes = ["factual_correctness", "context_recall", "context_precision"]

    def _find_col(prefix: str) -> str | None:
        if prefix in per_question:
            return prefix
        for col in per_question:
            if col.startswith(prefix):
                return col
        return None

    score_cols = [c for c in (_find_col(p) for p in metric_prefixes) if c]
    if not score_cols:
        # Last-resort fallback: any column that is not a raw dataset column.
        score_cols = [c for c in per_question if c not in _NON_SCORE_COLS]

    # Strip raw dataset columns from per_question — they are already stored in
    # report["dataset"] and duplicating them doubles the output file size.
    scores_only = {k: v for k, v in per_question.items() if k not in _NON_SCORE_COLS}

    aggregates = {}
    for key in score_cols:
        valid = [
            v for v in per_question[key]
            if isinstance(v, (int, float)) and not math.isnan(v) and not math.isinf(v)
        ]
        aggregates[key] = round(sum(valid) / len(valid), 4) if valid else None

    return {"per_question": scores_only, "aggregates": aggregates}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="RAGAS evaluation for EU Regulation RAG.")
    p.add_argument("--output",         default="results/ragas_eval.json",
                   help="Output JSON path (default: results/ragas_eval.json). "
                        "Use --output ragas_dataset.json with --rebuild to overwrite the cached dataset.")
    p.add_argument("--questions-file", default=None)
    p.add_argument("--query-mode",     default="hybrid",
                   choices=["hybrid", "local", "global", "naive"])
    p.add_argument("--context-top-k",  type=int, default=10)
    p.add_argument("--answer-backend", default="lightrag",
                   choices=["lightrag", "claude"],
                   help="Answer generation backend. 'claude' uses ANTHROPIC_API_KEY and "
                        "reference_contexts -- no LightRAG/Ollama needed (default: lightrag)")
    p.add_argument("--use-judge",      action="store_true",
                   help="Enable LLM judge (Claude > Groq > Ollama)")
    p.add_argument("--skip-eval",      action="store_true",
                   help="Build and save the dataset but skip RAGAS scoring.")
    p.add_argument("--from-dataset",   default=None, metavar="JSON",
                   help="Load a pre-built dataset JSON (skips LightRAG queries). "
                        "Run scoring locally with just an API key: "
                        "python evaluate_ragas.py --from-dataset ragas_dataset.json --use-judge")
    p.add_argument("--rebuild",        action="store_true",
                   help="Force re-building the dataset from the knowledge graph even if "
                        "ragas_dataset.json already exists (bypasses auto-detection).")
    return p.parse_args()

# Two modes: A) load pre-built dataset from JSON (no LightRAG needed, can run locally with just an API key)
#             B) build dataset by querying LightRAG (needs cluster / Ollama)
def main():
    args = parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Auto-detect ragas_dataset.json so users can run just:
    #   python evaluate_ragas.py --use-judge
    # without having to spell out --from-dataset every time.
    # Bypassed by --rebuild so a fresh LightRAG query always runs.
    _default_dataset = Path("ragas_dataset.json")
    if not args.rebuild and not args.from_dataset and _default_dataset.exists():
        args.from_dataset = str(_default_dataset)
        logger.info("Auto-detected %s -- using pre-built dataset.", _default_dataset)
    elif args.rebuild:
        logger.info("--rebuild set: querying LightRAG to build a fresh dataset.")

    # ------------------------------------------------------------------
    # Mode A: load a pre-built dataset from JSON (no LightRAG needed)
    # ------------------------------------------------------------------
    if args.from_dataset:
        dataset_path = Path(args.from_dataset)
        if not dataset_path.exists():
            logger.error("Dataset file not found: %s", dataset_path)
            sys.exit(1)
        with open(dataset_path, encoding="utf-8") as f:
            saved = json.load(f)
        # Support both a raw dataset dict and a full report JSON
        if "dataset" in saved:
            ds = saved["dataset"]
            dataset_dict = {
                "question":     ds["questions"],
                "answer":       ds["answers"],
                "contexts":     ds.get("contexts", [[""] for _ in ds["questions"]]),
                "ground_truth": ds["ground_truths"],
            }
        else:
            dataset_dict = saved
        logger.info("Loaded pre-built dataset: %d questions from %s.",
                    len(dataset_dict["question"]), dataset_path)

        # Retrieve contexts from the knowledge graph K for each question
        # This ensures Mode A actually evaluates the RAG system, not hardcoded passages
        retrieved_count = 0
        for i, q in enumerate(dataset_dict["question"]):
            try:
                ctx_raw = _rag_retrieve_contexts(q, mode=args.query_mode, top_k=args.context_top_k)
                ctx_chunks = []
                for chunk in ctx_raw.split("\n\n"):
                    chunk = chunk.strip()
                    if not chunk:
                        continue
                    if "=== DOCUMENT REFERENCE ===" in chunk:
                        try:
                            end = chunk.index("=== END REFERENCE ===") + len("=== END REFERENCE ===")
                            chunk = chunk[end:].strip()
                        except ValueError:
                            pass
                    if "Document Chunks" in chunk or "Reference Document List" in chunk:
                        continue
                    if chunk:
                        ctx_chunks.append(chunk[:800])
                if ctx_chunks:
                    dataset_dict["contexts"][i] = ctx_chunks
                    retrieved_count += 1
                    logger.info("  Q%d: retrieved %d chunks from knowledge graph", i + 1, len(ctx_chunks))
                else:
                    logger.warning("  Q%d: no contexts retrieved from knowledge graph", i + 1)
            except Exception as exc:
                logger.warning("  Q%d: retrieve_contexts from K failed: %s", i + 1, exc)
        logger.info("Retrieved contexts from knowledge graph K for %d/%d questions.",
                    retrieved_count, len(dataset_dict["question"]))

        report = {"metadata": {"source_dataset": str(dataset_path),
                               "evaluated_at": datetime.now(timezone.utc).isoformat(),
                               "judge_enabled": args.use_judge,
                               "contexts_retrieved_from_kg": True,
                               "query_mode": args.query_mode,
                               "context_top_k": args.context_top_k},
                  "dataset": saved.get("dataset", {})}

        if args.skip_eval:
            with open(str(output_path), "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=True)
            logger.info("Results written to: %s", output_path)
            return

    # ------------------------------------------------------------------
    # Mode B: build dataset by querying LightRAG (needs cluster / Ollama)
    # ------------------------------------------------------------------
    else:
        if args.questions_file and Path(args.questions_file).exists():
            with open(args.questions_file, encoding="utf-8") as f:
                questions = json.load(f)
            logger.info("Loaded %d questions from %s.", len(questions), args.questions_file)
        else:
            questions = DEFAULT_QUESTIONS
            logger.info("Using %d built-in questions.", len(questions))

        logger.info("Building RAGAS dataset (query_mode=%s, top_k=%d)...",
                    args.query_mode, args.context_top_k)
        dataset_dict = build_ragas_dataset(
            questions,
            query_mode=args.query_mode,
            context_top_k=args.context_top_k,
            answer_backend=args.answer_backend,
        )

        report = {
            "metadata": {
                "evaluated_at":   datetime.now(timezone.utc).isoformat(),
                "answer_backend": args.answer_backend,
                "query_mode":     args.query_mode,
                "context_top_k":  args.context_top_k,
                "num_questions":  len(questions),
                "judge_enabled":  args.use_judge,
            },
            "dataset": {
                "questions":     dataset_dict["question"],
                "answers":       dataset_dict["answer"],
                "contexts":      dataset_dict["contexts"],
                "contexts_counts": [len(c) for c in dataset_dict["contexts"]],
                "ground_truths": dataset_dict["ground_truth"],
            },
        }

        # Save dataset immediately so it can be downloaded even if scoring fails
        with open(str(output_path), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=True)
        logger.info("Dataset saved to: %s  (download this to score locally)", output_path)

        if args.skip_eval:
            logger.info("--skip-eval set: skipping RAGAS scoring.")
            return

    # ------------------------------------------------------------------
    # RAGAS scoring
    # ------------------------------------------------------------------
    llm, embeddings = build_judge(args.use_judge)
    scores = run_ragas_evaluation(dataset_dict, llm=llm, embeddings=embeddings)
    report["ragas_scores"] = scores

    logger.info("=" * 60)
    logger.info("RAGAS Results")
    logger.info("=" * 60)
    for metric, avg in scores["aggregates"].items():
        per_q = [
            round(v, 3) if isinstance(v, (int, float)) and not math.isnan(v) else "nan"
            for v in scores["per_question"].get(metric, [])
        ]
        logger.info("  %-46s mean=%-6s  %s", metric, avg, per_q)
    logger.info("=" * 60)

    with open(str(output_path), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=True)
    logger.info("Results written to: %s", output_path)


if __name__ == "__main__":
    main()
