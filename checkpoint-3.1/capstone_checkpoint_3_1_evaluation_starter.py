r"""Capstone Checkpoint 3.1 — Evaluation Infrastructure and Baseline Diagnosis (starter).
Jupytext-style cell markers (# %% / # %% [markdown]) — runnable as a
plain script AND openable as cells in VS Code / PyCharm / Jupytext.

This demonstration system is not your capstone system and 
does not use the Research Paper Navigator or Wikipedia corpus.
"""

# %% [markdown]
# # Capstone Checkpoint 3.1 — Evaluation Infrastructure and Baseline Diagnosis
# **MO-LLM Module 3 / Required Capstone Checkpoint (120 minutes)**
#
# ## What this checkpoint is
#
# #
# This mirrors **Lab 3.1** (an LLM-judge that scores answers pass/fail against grading
# notes), applied to your capstone system. 
# You have a baseline retrieval system from Checkpoint 2.1. In this checkpoint, 
# you will use a structured evaluation approach to measure baseline performance, diagnose strengths 
# and weaknesses, and examine whether the evaluation framework detects problematic outputs.
# The starter script includes a small demonstration corpus and retriever to illustrate the 
# evaluation workflow. Apply the same evaluation approach to your selected capstone scenario and 
# baseline retrieval system. The graded deliverable is the completed Capstone Checkpoint 3.1 worksheet.
#
# **Learning outcomes (Module 3):**
# 1. Define evaluation metrics that reflect the real-world performance requirements of an LLM-powered retrieval system.
# 2. Identify key variables that influence system performance during evaluation and development.
# 3. Use language models to support evaluation tasks while avoiding common pitfalls.
# 4. Evaluate the performance of a retrieval-augmented system during development using a structured evaluation framework.

# %% [markdown]
# ## Step 1 — Keep your capstone scenario
#
# Use the **same scenario and baseline retriever** from Checkpoints 1.1 and 2.1.
#
# | Scenario | Corpus |
# |---|---|
# | **Research Paper Navigator** | ~150 research-paper PDFs (`Labs/CapstoneDatasets/ResearchPapers/`) |
# | **Wikipedia Retrieval Engine** | ~2,400 Wikipedia HTML articles (`Labs/CapstoneDatasets/Wikipedia/`) |

# %% [markdown]
# ## Setup (~5 min)
#
# 1. **Python 3.11 or 3.12.**
# 2. `pip install langchain-openai langchain-core python-dotenv`
# 3. Use the OpenRouter API key provided for this program.
# 4. Create a `.env` file next to this script: `OPENROUTER_API_KEY=sk-or-v1-...`
#
# Runs on a tiny built-in sample corpus, so you do not need to prepare your own dataset.
# It still requires an OpenRouter API key to run the LLM (it is not offline or free of API
# calls). You apply the same evaluation approach to your real system for the report.

# %%
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import os
import re
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

# %%
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "openai/gpt-5.4-mini"  # latest small OpenAI model, fast; covered by course credits
TEMPERATURE = 0.2
TOP_K = 5
LOG_PATH = Path.cwd() / "checkpoint_3_1_evaluation.log"

SCENARIO = "research_papers"   # "research_papers" or "wikipedia"

SCRIPT_DIR = Path(__file__).resolve().parent
PDF_DIR = SCRIPT_DIR / "ResearchPapers"
EMBEDDING_MODEL = "openai/text-embedding-3-small"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
CHROMA_DIR = SCRIPT_DIR / f"chroma_db_{CHUNK_SIZE}"
CANDIDATE_POOL = 10        # Candidates pulled from EACH retriever before fusion
WEIGHT_BM25 = 0.5
WEIGHT_VECTOR = 0.5


ANSWER_SYSTEM = (
    "You are a helpful assistant. Answer the question using ONLY the provided "
    "documents, and quote from them where you can. If the documents do not contain "
    "the answer, say so rather than guessing."
)
JUDGE_SYSTEM = (
    "You are a strict evaluator. You are given an ANSWER and GRADING NOTES describing "
    "what a correct answer must contain. Reply with exactly one word: 'pass' if the "
    "answer satisfies the grading notes, or 'fail' if it does not."
)


# %%
def check_api_key() -> str:
    load_dotenv()
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Use the OpenRouter API key "
            "provided for this program, put it in a .env file next to this "
            "script, and rerun."
        )
    return key


def make_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=TEMPERATURE,
        api_key=check_api_key(),
        base_url=OPENROUTER_BASE_URL,
    )


def log(label: str, text: str) -> None:
    ts = datetime.now().isoformat(timespec="seconds")
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(f"[{ts}] {label}\n{text}\n{'-' * 72}\n")

# ─── Vector side (from Lab 2.1) ──────────────────────────────────────
def get_embeddings() -> OpenAIEmbeddings:
    api_key = check_api_key()
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        check_embedding_ctx_length=False,  # send text to OpenRouter, not token IDs
        chunk_size=128,                    # emails per embedding request
    )

def build_or_load_db(chunks: list, chroma_dir: str = CHROMA_DIR) -> Chroma:
    """Reuse the saved index, or embed the chunks and save a new one."""
    cache = Path(chroma_dir)
    if cache.is_dir() and any(cache.iterdir()):
        print(f"Loading saved vector index from {cache} (no document embedding calls).")
        return Chroma(persist_directory=str(cache), embedding_function=get_embeddings())

    # Persist the vector store to disk for reuse without re-embedding.
    vector_store = Chroma.from_documents(chunks, get_embeddings(), persist_directory=str(cache))

    # Print a message indicating that the vector index has been saved and how many emails were embedded.
    print(f"Saved vector index to {cache} (embedded {len(chunks)} chunks).")

    return vector_store

# %% [markdown]
# ## Demonstration corpus + retriever (provided to illustrate the evaluation workflow)

# %%

all_pages = []
for path in sorted(PDF_DIR.glob("*.pdf")):  # [:5] limit to 5 PDFs for this tiny sample
    # 1. create a PyPDFLoader for this path (cast to str for PyPDFLoader)
    pdf_loader = PyPDFLoader(str(path))

    try:
        # 2. load it (inside try/except, so a bad PDF prints a warning and the loop continues)
        pages = pdf_loader.load()

        # 3. add its pages to all_pages with extend
        all_pages.extend(pages)
    except Exception as e:
        print(f"Warning: Failed to load {path}: {e}")

print(f"Loaded {len(all_pages)} pages")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)
# Split the loaded pages into chunks for retrieval
pdf_chunks = text_splitter.split_documents(all_pages)

# Add a chunk_id to each chunk for retrieval and citation
for i, chunk in enumerate(pdf_chunks):
    # Including the source filename and a 1-based index in the chunk_id helps identify the chunk's origin
    chunk.metadata["chunk_id"] = f"{Path(chunk.metadata['source']).name}::{i+1}"

# Create a dictionary mapping chunk_id to the chunk for easy retrieval
DOC_BY_ID = {chunk.metadata["chunk_id"]: chunk for chunk in pdf_chunks}

# Build or load the vector database for retrieval
db = build_or_load_db(pdf_chunks)



# %% [markdown]
# ## Step 2 — The baseline retriever (provided)
#
# A simple keyword-overlap retriever scores each document by how many query words
# it shares, and returns the top-k. This is the smallest possible baseline (a stand-in
# for the BM25 / vector / hybrid retriever you built in the Module 2 labs). The
# `answer` function then asks the LLM using only the retrieved documents.

# %%
# ─── Provided: keyword + vector building blocks ──────────────────────
_STOPWORDS = {
    "a", "an", "the", "and", "but", "or", "nor", "so", "yet", "for",
    "in", "on", "at", "to", "of", "by", "with", "from", "into", "onto", "upon",
    "about", "above", "below", "between", "through", "during", "before", "after",
    "under", "over", "around", "along", "across", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "i", "we", "you", "he", "she", "it", "they", "me", "us", "him", "her", "them",
    "my", "our", "your", "his", "its", "their", "this", "that", "these", "those",
    "as", "if", "up", "out", "not", "no",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]

def _normalize(scores: list[float], invert: bool = False) -> list[float]:
    """Min-max scale a list of scores to [0, 1]. If invert is True, flip the scores 
    so a LOW raw value (e.g., a small vector distance = very similar) becomes a HIGH 
 normalized score."""
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [0.5] * len(scores)  # all equal → neutral
    norm = [(s - lo) / (hi - lo) for s in scores]
    return [1.0 - n for n in norm] if invert else norm

class HybridRetriever:
    def __init__(self, chunks: list, db: Chroma):
    
        # Keyword index over the same chunks (kept in memory).
        self._ids = [c.metadata["chunk_id"] for c in chunks]
        # Prepare the text content of each chunk for BM25 scoring.
        self._contents = [c.page_content for c in chunks]
        # Tokenize the documents for BM25 scoring.
        self._tokenized_documents = [tokenize(doc) for doc in self._contents]

        # Check that the tokenized documents contain searchable tokens; if not, raise an error.
        if not any(self._tokenized_documents):
            raise ValueError("The chunks contain no searchable tokens.")

        # Initialize the BM25 retriever with the tokenized documents.
        self._bm25 = BM25Okapi(self._tokenized_documents)

        # Validate the weights for BM25 and vector retrieval. They must be nonnegative, and at least one must be positive.
        if min(WEIGHT_BM25, WEIGHT_VECTOR) < 0 or WEIGHT_BM25 + WEIGHT_VECTOR <= 0:
            # If the weights are invalid, raise a ValueError with a descriptive message.
            raise ValueError("Weights must be nonnegative and at least one must be positive.")
        # Store the vector database for later use in retrieval.
        self._db = db
        print(f"Hybrid retriever ready over {len(self._ids)} chunks.")

    # Provided single-retriever helpers. BM25: higher score = better.
    # Vector: returns a DISTANCE, lower = better.
    def _bm25_topk(self, query: str, k: int) -> list[tuple[str, str, float]]:
        tokens = tokenize(query)
        if not tokens or k <= 0:
            return []
        scores = self._bm25.get_scores(tokens)
        # Unmatched queries otherwise return arbitrary zero-score chunks. Use lexical
        # overlap, not score > 0: BM25 scores may be zero/negative in small corpora.
        query_terms = set(tokens)
        candidates = [i for i, doc in enumerate(self._tokenized_documents)
                      if query_terms.intersection(doc)]
        top = sorted(candidates, key=lambda i: scores[i], reverse=True)[:k]
        return [(self._ids[i], self._contents[i], scores[i]) for i in top]

    def _vector_topk(self, query: str, k: int) -> list[tuple[str, str, float]]:
        if not query.strip() or k <= 0:
            return []
        results = self._db.similarity_search_with_score(query, k=k)
        return [(d.metadata["chunk_id"], d.page_content, s) for d, s in results]

    def getTopK(self, query: str, k: int) -> list[tuple[str, str, float]]:
        """Return the top k chunks by combining BM25 keyword and vector search scores.

        Each method's candidate scores are normalized to 0-1 (vector distances are
        inverted so closer is better), then combined with the configured weights.
        A chunk found by only one method gets only that method's share. If one
        weight is zero, the other method's results are returned directly.

        Each result is (chunk_id, text, score), best first. A blank query or
        k <= 0 returns an empty list.
        """

        if query is None or not query.strip() or k <= 0:
            return []

        # If one of the weights is zero, return only the other retriever's results, with vector distances inverted to a score.
        if WEIGHT_BM25 <= 0:
            return [(name, content, -distance)
                                for name, content, distance in self._vector_topk(query, k)]

        # If the vector weight is zero, return only the BM25 results.
        if WEIGHT_VECTOR <= 0:
            return self._bm25_topk(query, k)

        # Retrieve top candidates from both BM25 and vector retrievers
        bm25_results = self._bm25_topk(query, CANDIDATE_POOL)
        vector_results = self._vector_topk(query, CANDIDATE_POOL)

        # Normalize the scores for both BM25 and vector results
        bm25_scores = []
        for score in bm25_results:
            bm25_scores.append(score[2])
        bm25_normalized = _normalize(bm25_scores, invert=False)

        vector_scores = []
        for score in vector_results:
            vector_scores.append(score[2])
        vector_normalized = _normalize(vector_scores, invert=True)

        # Combine the results with weighted sum
        combined_results = {}
        # Add BM25 results to the combined results dictionary with their normalized scores
        for i, (name, content, _) in enumerate(bm25_results):
            combined_results[name] = (content, bm25_normalized[i] * WEIGHT_BM25)

        # Add vector results to the combined results dictionary, updating scores if the email is already present
        for i, (name, content, _) in enumerate(vector_results):
            if name in combined_results:
                # If the email is already present in the combined results, update its score by adding the weighted vector score to the existing score
                combined_results[name] = (content, combined_results[name][1] + vector_normalized[i] * WEIGHT_VECTOR)
            else:
                # If the email is not present in the combined results, add it with its weighted vector score
                combined_results[name] = (content, vector_normalized[i] * WEIGHT_VECTOR)

        # Sort the combined results by score in descending order and return the top k
        sorted_results = sorted(combined_results.items(), key=lambda x: x[1][1], reverse=True)[:k]
        return [(name, content, score) for name, (content, score) in sorted_results]
    
retriever = HybridRetriever(pdf_chunks, db)


def retrieve(query: str, k: int = TOP_K) -> list[tuple[str, float]]:
    """Hybrid retrieval: return the top-k (chunk_id, score) pairs from HybridRetriever."""
   
    scored = retriever.getTopK(query, k)
   
    return [(chunk_id, score) for chunk_id, _, score in scored]


def answer(llm: ChatOpenAI, query: str, doc_ids: list[str]) -> str:
    ## Ask the LLM to answer the query using only the retrieved documents. 
    # Each document is labeled with its chunk_id and page number for citation. 
    # If the retrieved documents don’t contain the answer, the system prompt tells the LLM to say so rather than guess.
    context = "\n\n".join(
        f"[{i}, p. {DOC_BY_ID[i].metadata.get('page', 0) + 1}] {DOC_BY_ID[i].page_content}"
        for i in doc_ids if i in DOC_BY_ID
    )
    messages = [
        SystemMessage(content=ANSWER_SYSTEM),
        HumanMessage(content=f"Documents:\n{context}\n\nQuestion: {query}"),
    ]
    return llm.invoke(messages).content


# %% [markdown]
# ## Step 2 — The evaluation metric (provided)
#
# A simple **LLM-judge** that returns pass/fail by checking an answer against grading
# notes — the same idea as Lab 3.1's DiscreteMetric, written directly here so the
# checkpoint needs no extra packages. Tuning this metric (stricter notes, a 'partial'
# level, a stronger judge model) is part of the diagnosis.

# %%
def judge(llm: ChatOpenAI, answer_text: str, grading_notes: str) -> str:
    messages = [
        SystemMessage(content=JUDGE_SYSTEM),
        HumanMessage(content=f"ANSWER:\n{answer_text}\n\nGRADING NOTES:\n{grading_notes}\n\nVerdict (pass/fail):"),
    ]
    verdict = llm.invoke(messages).content.strip().lower()
    return "pass" if "pass" in verdict else "fail"


# %% [markdown]
# ## Step 3 — Your evaluation set (TODO)
#
# Define the test set your evaluation runs on. Each item is a question plus
# **grading notes** — a short description of what a correct answer must contain (the
# judge checks the answer against these). Good evaluation sets include questions you
# expect to pass AND questions that probe known weaknesses.
#
# Return a list of 3-5 dicts: `{"question": "...", "grading_notes": "..."}`.

# %%
def my_eval_set() -> list[dict]:
    """Evaluation set for the Research Paper Navigator.

    Reuses the Checkpoint 2.1 queries (known ground truth), covering a precise
    fact, a verbatim quote, named entities, a paraphrased query and a
    multi-paper comparison. The quote question is expected to fail (in 2.1 the
    model quoted the second sentence of the abstract instead of the first).
    """
    return [
        # Krawiec & Solar-Lezama (PPSN 2014): precise fact
        # 2.1 result (1000/top-5): pass. 1.1 without retrieval: 11 benchmarks, 5 domains.
        {
            "question": (
                "In the paper 'Improving Genetic Programming with Behavioral Consistency "
                "Measure' (Krawiec and Solar-Lezama, PPSN 2014), how many benchmarks did "
                "the authors use to evaluate their consistency measure, and how many "
                "different domains did they represent?"
            ),
            "grading_notes": (
                "The correct answer should state that the authors used 35 benchmarks "
                "representing three different domains."
            ),
        },
        # Krawiec & Solar-Lezama: verbatim quote (expected to FAIL)
        # 2.1 result (1000/top-5): quoted the second sentence instead of the first.
        {
            "question": (
                "Quote, word for word, the first sentence of the abstract of 'Improving "
                "Genetic Programming with Behavioral Consistency Measure' (Krawiec and "
                "Solar-Lezama, PPSN 2014)."
            ),
            "grading_notes": (
                "The correct answer must quote exactly: 'Program synthesis tasks usually "
                "specify only the desired output of a program and do not state any "
                "expectations about its internal behavior.' Any other sentence, or a "
                "truncated or paraphrased version, is incorrect."
            ),
        },
        # Xiang & Vaidya (file: DBLP_conf_ppopp_KurajSP22.pdf): named entities
        # 2.1 result (1000/top-5): pass. 1.1 without retrieval: Cure and "Orbe".
        {
            "question": (
                "In the paper 'Global Stabilization for Causally Consistent Partial "
                "Replication' (Xiang and Vaidya), which two previous systems does the "
                "abstract name as using global stabilization, and what assumption about "
                "replication do all previous global stabilization designs make?"
            ),
            "grading_notes": (
                "The correct answer should name GentleRain and Cure as the two previous "
                "systems, and state that previous global stabilization designs assume "
                "full replication."
            ),
        },
        # Gu et al. (ACL 2024): paraphrased, avoids the term "counterfeit samples"
        # 2.1 result (1000/top-5): pass.
        {
            "question": (
                "Which paper studies whether code-generating language models can recognize "
                "subtly wrong programs that they produced themselves, and what did it find?"
            ),
            "grading_notes": (
                "The correct answer should identify 'The Counterfeit Conundrum' (Gu et al., "
                "ACL 2024) and state that models often fail to recognize these subtly wrong "
                "programs as incorrect, reason about their execution as if they were "
                "correct, and repair them poorly."
            ),
        },
        # Xiang & Vaidya vs Zhu et al. (file: DBLP_conf_pldi_Solar-LezamaJB08.pdf): multi-paper
        # 2.1 result (1000/top-5): pass; with 500/top-5 one paper was crowded out.
        {
            "question": (
                "Compare these two papers: 'Global Stabilization for Causally Consistent "
                "Partial Replication' (Xiang and Vaidya) and 'Enhance Sketch Recognition's "
                "Explainability via Semantic Component-Level Parsing' (Zhu et al., AAAI 2024). "
                "What problem does each address, and how do their approaches differ?"
            ),
            "grading_notes": (
                "The correct answer should say that Xiang and Vaidya address causal "
                "consistency in partially replicated distributed storage using global "
                "stabilization, that Zhu et al. address explainable sketch recognition using "
                "a semantic component-level memory module, and that they are unrelated "
                "fields with different methods."
            ),
        },
    ]
# %% [markdown]
# Run the demonstration code to understand the evaluation workflow. Then apply the same evaluation 
# design to your own capstone baseline system, using its retrieval and answer-generation functions. 
# Record results from your capstone system in the worksheet.
#
# ## Step 4 — Run the baseline evaluation
#
# Answers each question with the baseline retriever, scores it with the judge, and
# reports the pass rate. This is your baseline diagnosis: the failures are what you
# analyse in the report.

# %%
def run_evaluation() -> None:
    llm = make_llm()
    eval_set = my_eval_set()
    passes = 0
    print(f"Checkpoint 3.1 — baseline evaluation  |  scenario: {SCENARIO}\n")
    for i, item in enumerate(eval_set, 1):
        hits = retrieve(item["question"], TOP_K)
        ans = answer(llm, item["question"], [doc_id for doc_id, _ in hits]) if hits else "(no documents retrieved)"
        verdict = judge(llm, ans, item["grading_notes"])
        passes += verdict == "pass"
        print("=" * 72)
        print(f"Q{i}: {item['question']}")
        print(f"  retrieved={hits}  verdict={verdict.upper()}")
        print(f"  answer: {ans}")
        log(f"Q{i}: {item['question']}", f"retrieved={hits}\nverdict={verdict}\nanswer={ans}")
    print("=" * 72)
    print(f"Baseline pass rate: {passes}/{len(eval_set)}")


# %% [markdown]
# ## Step 5 — Validate the framework: can it catch a manipulated answer? (provided)
#
# A good evaluation framework must FAIL a wrong answer, not just pass good ones. This
# takes a question your corpus can answer, produces a correct answer, then feeds the
# judge a deliberately manipulated (false) answer — and checks that the judge flags it.
# This is your "evaluation framework validation" evidence for the report.

# %%
def validate_framework() -> None:
    llm = make_llm()
    q = ("In the paper 'Improving Genetic Programming with Behavioral Consistency "
         "Measure' (Krawiec and Solar-Lezama, PPSN 2014), how many benchmarks did "
         "the authors use, and how many different domains did they represent?")
    notes = ("The correct answer should state that the authors used 35 benchmarks "
             "representing three different domains.")

    good = answer(llm, q, [doc_id for doc_id, _ in retrieve(q)])
    manipulated = ("The authors evaluated the measure on 11 benchmarks spanning "
                   "5 different domains.")
    good_verdict = judge(llm, good, notes)
    manip_verdict = judge(llm, manipulated, notes)
    print("\n--- Framework validation ---")
    print(f"  correct answer   -> {good_verdict.upper()}   (expected PASS)")
    print(f"  manipulated answer -> {manip_verdict.upper()}   (expected FAIL)")
    print("  The framework works if it PASSES the correct answer and FAILS the manipulated one.")
    log("FRAMEWORK VALIDATION", f"good={good_verdict} manipulated={manip_verdict}")
# %%
run_evaluation()
validate_framework()

# %% [markdown]
# ## Step 6 — Your written responses in the Capstone Checkpoint 3.1 worksheet
#
# Complete the Capstone Checkpoint 3.1 worksheet using evidence from your capstone evaluation.
# Address the seven sections: system overview, evaluation design, testing approach, baseline results, 
# performance analysis, evaluation framework validation, and reflection and next steps.
#
# 1. **System overview** — your scenario and your 2.1 baseline retriever.
# 2. **Evaluation design** — your criteria and metric (what "correct" means; how the
#    judge decides pass/fail; any thresholds).
# 3. **Testing approach** — how you built your evaluation set and ran it.
# 4. **Baseline results** — the pass/fail outcomes and where the system falls short.
# 5. **Performance analysis** — what the results reveal about strengths, weaknesses,
#    and failure modes.
# 6. **Evaluation framework validation** — show your framework detects a degraded or
#    manipulated output (use the Step 5 result, or your own).
# 7. **Reflection and next steps** — limitations of your evaluation and what you'll
#    improve (this motivates the advanced retrieval in Checkpoint 4.1).
