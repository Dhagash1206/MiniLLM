"""Answer questions from Wikipedia with retrieval-augmented generation.

    python -m MiniLLM.RAG.Answer "Who was the second person to walk on the Moon?"     # Qwen3-4B-Instruct, bf16
    python -m MiniLLM.RAG.Answer --trace "What is the capital of the country that hosted Eurovision 2025?"
    python -m MiniLLM.RAG.Answer --compare "Who won the 2025 Nobel Prize in Literature?"   # with vs without
    python -m MiniLLM.RAG.Answer --json "..."              # machine-readable: answer, sources, scores, timings
    python -m MiniLLM.RAG.Answer --show-passages "..."     # print the passage texts
    python -m MiniLLM.RAG.Answer --retriever bm25 --no-planner --no-verify --rounds 1 "..."   # the classic pipeline
    python -m MiniLLM.RAG.Answer --offline "..."           # cached pages only
    python -m MiniLLM.RAG.Answer --model checkpoints/sft/latest "..."   # a MiniLLM checkpoint instead

Pipeline per question (every stage can be switched off):
  plan      the model proposes article titles, keyword searches and a hypothetical answer      Planner.py
  fetch     those titles + search hits, rendered with tables and infoboxes                      WikiSource.py
  chunk     ~256-token passages cut at section, paragraph, table-row and sentence boundaries     Chunker.py
  rank      BM25 + dense embeddings fused with RRF, then a cross-encoder reranker              Retriever.py
  answer    the top passages within the token budget; at most 2 sentences, citing [n]
  verify    the model scores whether the passages state the answer                           Grounding.py
  iterate   NOT FOUND or unsupported -> follow-up plan from what was found (multi-hop), up to --rounds
  fallback  still nothing -> an answer from the model's own knowledge, labelled as such
Base (non-chat) checkpoints cannot plan, cite or verify, so they get retrieval + a "Question: ... Answer:" prompt.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field, replace

import torch

from MiniLLM.Evaluation.EvalUtils import HF_PREFIX, load_eval_model, load_eval_tokenizer, pick_device
from MiniLLM.Evaluation.TextGeneration import format_prompt, generate_text
from MiniLLM.RAG.Chunker import (
    DEFAULT_OVERLAP_TOKENS,
    DEFAULT_PASSAGE_TOKENS,
    Passage,
    chunk_page,
    token_counter,
)
from MiniLLM.RAG.Encoders import DEFAULT_ENCODER, DEFAULT_RERANKER, CrossEncoderReranker, DenseEncoder
from MiniLLM.RAG.Grounding import (
    NOT_FOUND,
    cited_numbers,
    drop_invalid_citations,
    is_not_found,
    limit_sentences,
    normalize_citations,
    split_evidence,
    strip_citations,
    support_probability,
)
from MiniLLM.RAG.Planner import QueryPlanner, SearchPlan
from MiniLLM.RAG.Retriever import DEFAULT_CANDIDATES, DEFAULT_MAX_PER_PAGE, HybridRetriever, RankedPassage
from MiniLLM.RAG.WikiSource import DEFAULT_CACHE_DIR, WikiPage, WikiSource, search_query_from_question
from MiniLLM.Training.TrainingUtils import resolve_checkpoint

DEFAULT_TOKEN_BUDGET = 2048
DEFAULT_MAX_NEW_TOKENS = 256  # the evidence lines and the answer
DEFAULT_PLANNER_TOKENS = 160
DEFAULT_TOP_K = 5
DEFAULT_PAGES = 6
DEFAULT_ROUNDS = 2
DEFAULT_MAX_SENTENCES = 2
SUPPORT_THRESHOLD = 0.5
# Below this the verifier is sure the passages do not state the answer (support 0.001 for "Nolan was born in London
# [2]. However, the passages do not specify Nolan's birthplace."): the answer is the model's own knowledge with a
# borrowed citation, so it is labelled as such instead of being shown as a Wikipedia answer.
UNSUPPORTED_THRESHOLD = 0.1
# A follow-up round exists to look something up, so what it finds must reach the prompt: ranked against the
# original question, the first hop's passages ("97th Academy Awards") kept all five slots and the "Anora" pages
# fetched for the second hop never got in. This many slots go to the best passages from the round's new pages.
NEW_EVIDENCE_SLOTS = 2
MAX_QUESTION_QUERIES = 2  # follow-up queries phrased as questions also steer reranking, like a sub-question
# Base checkpoints loop without a penalty. HF applies it to prompt tokens too, so for chat models it would push
# the answer away from the names in the passages (it is what the answer should copy): off for them.
BASE_REPETITION_PENALTY = 1.15
CHAT_REPETITION_PENALTY = 1.0
# The 42M MiniLLM models could not use the passages (0/15 correct), so a pretrained instruct model answers by default.
DEFAULT_MODEL = "hf:Qwen/Qwen3-4B-Instruct-2507"
HF_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
CHAT_MODEL_MARKERS = ("sft", "dpo", "instruct", "chat")
SENTENCE_WORDS = {1: "one sentence", 2: "two sentences", 3: "three sentences"}
INSTRUCTION = (
    "Answer the question using only the numbered Wikipedia passages. Tables are written one row per line as "
    '"Column: value" pairs. Reply in this format:\n'
    "Evidence: the facts from the passages that answer each part of the question, each cited like [1] or [2][3]\n"
    "Answer: the answer in at most {sentences}, citing the passages you used\n"
    "The answer may combine facts from several passages. "
    f'If the passages do not contain the answer, reply "Answer: {NOT_FOUND}".'
)
CLOSED_BOOK_INSTRUCTION = "Answer the question in at most {sentences}."
FALLBACK_PREFIX = "Not found on Wikipedia. From the model's own knowledge:"
# Base models keep going after the answer (often with a new "Question:"); the answer is one line.
BASE_STOP_STRINGS = ["\n"]
SOURCE_WIKIPEDIA, SOURCE_MODEL, SOURCE_NONE = "wikipedia", "model", "none"


@dataclass
class RoundTrace:
    plan: SearchPlan
    new_pages: list[str]  # titles fetched in this round
    ranked: list[RankedPassage]
    answer: str  # the model's answer before any fallback
    support: float | None
    evidence: str = ""  # the facts the model listed before answering


@dataclass
class RAGAnswer:
    question: str
    answer: str  # with [n] citations pointing into `passages`
    passages: list[Passage]  # passages that fit into the prompt
    prompt_tokens: int
    retrieved: list[Passage] = field(default_factory=list)  # ranked top-k before the budget cut
    ranked: list[RankedPassage] = field(default_factory=list)
    citations: list[int] = field(default_factory=list)  # 1-based numbers into `passages`
    support: float | None = None  # P(the prompt passages state the answer), from the verifier
    source: str = SOURCE_WIKIPEDIA  # wikipedia | model (closed book, or fallback) | none
    rounds: list[RoundTrace] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def clean_answer(self) -> str:
        return strip_citations(self.answer)

    @property
    def cited_passages(self) -> list[Passage]:
        return [self.passages[number - 1] for number in self.citations if 1 <= number <= len(self.passages)]

    @property
    def verified(self) -> bool:
        return self.source == SOURCE_WIKIPEDIA and self.support is not None and self.support >= SUPPORT_THRESHOLD


def sentences_phrase(max_sentences: int) -> str:
    return SENTENCE_WORDS.get(max_sentences, f"{max_sentences} sentences")


def format_passages(passages: list[Passage]) -> str:
    """Numbered passages; line breaks are kept because table rows are one per line."""
    blocks = []
    for number, passage in enumerate(passages, start=1):
        lines = (" ".join(line.split()) for line in passage.text.splitlines())
        blocks.append(f"[{number}] {passage.label}\n" + "\n".join(line for line in lines if line))
    return "\n\n".join(blocks)


def build_prompt(question: str, passages: list[Passage], chat: bool, max_sentences: int = DEFAULT_MAX_SENTENCES) -> str:
    """The user turn (chat) or the whole prompt (base). generate_text wraps the chat turn in ChatML."""
    sentences = sentences_phrase(max_sentences)
    if chat:
        if not passages:
            return f"{CLOSED_BOOK_INSTRUCTION.format(sentences=sentences)}\n\nQuestion: {question}"
        instruction = INSTRUCTION.format(sentences=sentences)
        return f"{instruction}\n\nPassages:\n{format_passages(passages)}\n\nQuestion: {question}"
    if not passages:
        return f"Question: {question}\nAnswer:"
    return f"Wikipedia passages:\n{format_passages(passages)}\n\nQuestion: {question}\nAnswer:"


def prompt_token_count(tokenizer, prompt: str, chat: bool) -> int:
    return len(tokenizer.encode(format_prompt(tokenizer, prompt, chat), add_special_tokens=False))


def fit_prompt(
    question: str,
    passages: list[Passage],
    tokenizer,
    prompt_budget: int,
    chat: bool,
    max_sentences: int = DEFAULT_MAX_SENTENCES,
) -> tuple[str, list[Passage], int]:
    """Largest prompt within prompt_budget tokens: drop the lowest-ranked passages first, then trim the best one.

    Returns (prompt, passages used, prompt tokens). Without room for any passage it falls back to no retrieval.
    """
    for count in range(len(passages), 0, -1):
        prompt = build_prompt(question, passages[:count], chat, max_sentences)
        tokens = prompt_token_count(tokenizer, prompt, chat)
        if tokens <= prompt_budget:
            return prompt, passages[:count], tokens

    if passages:
        best = passages[0]
        empty = build_prompt(question, [replace(best, text="")], chat, max_sentences)
        overhead = prompt_token_count(tokenizer, empty, chat)
        passage_ids = tokenizer.encode(best.text, add_special_tokens=False, verbose=False)
        room = prompt_budget - overhead
        # decode -> encode is not exactly length-preserving, so shrink until the rebuilt prompt really fits.
        while room > 0:
            trimmed = replace(best, text=tokenizer.decode(passage_ids[:room]).strip())
            prompt = build_prompt(question, [trimmed], chat, max_sentences)
            tokens = prompt_token_count(tokenizer, prompt, chat)
            if tokens <= prompt_budget:
                return prompt, [trimmed], tokens
            room -= max(1, tokens - prompt_budget)

    prompt = build_prompt(question, [], chat, max_sentences)
    return prompt, [], prompt_token_count(tokenizer, prompt, chat)


@dataclass
class _Attempt:
    answer: str
    passages: list[Passage]
    prompt_tokens: int
    found: bool
    citations: list[int] = field(default_factory=list)
    support: float | None = None
    evidence: str = ""


class WikiRAG:
    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        wiki: WikiSource,
        chat: bool,
        top_k: int = DEFAULT_TOP_K,
        pages: int = DEFAULT_PAGES,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        passage_tokens: int = DEFAULT_PASSAGE_TOKENS,
        overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
        repetition_penalty: float | None = None,
        encoder=None,
        reranker=None,
        candidates: int = DEFAULT_CANDIDATES,
        max_per_page: int = DEFAULT_MAX_PER_PAGE,
        use_planner: bool = True,
        verify: bool = True,
        rounds: int = DEFAULT_ROUNDS,
        max_sentences: int = DEFAULT_MAX_SENTENCES,
        fallback: bool = True,
    ):
        self.model, self.tokenizer, self.device, self.wiki, self.chat = model, tokenizer, device, wiki, chat
        self.top_k, self.pages = top_k, pages
        context = model.config.max_seq_len
        self.token_budget = min(token_budget, context)
        # generate_texts caps new tokens at half the context; mirror that so the budget arithmetic matches.
        self.max_new_tokens = min(max_new_tokens, context // 2)
        self.prompt_budget = self.token_budget - self.max_new_tokens
        self.passage_tokens, self.overlap_tokens = passage_tokens, overlap_tokens
        if repetition_penalty is None:
            repetition_penalty = CHAT_REPETITION_PENALTY if chat else BASE_REPETITION_PENALTY
        self.repetition_penalty = repetition_penalty
        self.retriever = HybridRetriever(encoder, reranker, candidates=candidates, max_per_page=max_per_page)
        # Planning, citing and self-verification need an instruction-following model.
        planner_tokens = min(DEFAULT_PLANNER_TOKENS, context // 2)
        self.planner = QueryPlanner(self._generate, planner_tokens) if chat and use_planner else None
        self.verify = chat and verify
        self.max_rounds = max(1, rounds)
        self.max_sentences = max_sentences
        self.fallback = fallback
        self.count_tokens = token_counter(tokenizer)
        self._passages_by_url: dict[str, list[Passage]] = {}

    # ---- building blocks ---------------------------------------------------------------------------------
    def _generate(self, prompt: str, max_new_tokens: int) -> str:
        return generate_text(
            self.model,
            self.tokenizer,
            prompt,
            self.device,
            self.chat,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            repetition_penalty=self.repetition_penalty,
            stop_strings=None if self.chat else BASE_STOP_STRINGS,
        ).strip()

    def passages_for(self, page: WikiPage) -> list[Passage]:
        if page.url not in self._passages_by_url:
            self._passages_by_url[page.url] = chunk_page(
                page, self.count_tokens, self.passage_tokens, self.overlap_tokens
            )
        return self._passages_by_url[page.url]

    def rank(
        self,
        question: str,
        pages: list[WikiPage],
        queries: list[str] = (),
        hypothesis: str = "",
        subquestions: list[str] = (),
    ) -> list[RankedPassage]:
        passages = [passage for page in pages for passage in self.passages_for(page)]
        return self.retriever.rank(
            question, passages, self.top_k, extra_queries=queries, hypothesis=hypothesis, subquestions=subquestions
        )

    def retrieve(self, question: str) -> list[Passage]:
        """One retrieval round without planning: keyword search, fetch, rank."""
        return [ranked.passage for ranked in self.rank(question, self.wiki.pages_for_question(question, self.pages))]

    def _attempt(self, question: str, ranked: list[RankedPassage], timings: dict[str, float]) -> _Attempt:
        passages = [item.passage for item in ranked]
        prompt, used, prompt_tokens = fit_prompt(
            question, passages, self.tokenizer, self.prompt_budget, self.chat, self.max_sentences
        )
        with _timed(timings, "generate"):
            raw = self._generate(prompt, self.max_new_tokens)
        if not self.chat:
            return _Attempt(raw, used, prompt_tokens, found=bool(raw))
        evidence, text = split_evidence(normalize_citations(raw))
        if not used or is_not_found(text):
            return _Attempt(text, used, prompt_tokens, found=False, evidence=evidence)
        text = limit_sentences(drop_invalid_citations(text, len(used)), self.max_sentences)
        citations = cited_numbers(text)
        support = None
        if self.verify:
            # Judged against every passage the model saw, not only the cited ones: a multi-hop answer ("Bern")
            # may cite the passage for the last hop only, which alone does not answer the question.
            with _timed(timings, "verify"):
                support = support_probability(
                    self.model, self.tokenizer, self.device, question, text, format_passages(used)
                )
        return _Attempt(text, used, prompt_tokens, True, citations, support, evidence)

    def _reserve_new_evidence(
        self,
        question: str,
        ranked: list[RankedPassage],
        new_pages: list[WikiPage],
        plan: SearchPlan,
        subquestions: list[str],
    ) -> list[RankedPassage]:
        """Give up to NEW_EVIDENCE_SLOTS of the lowest-ranked slots to the best passages from this round's pages."""
        new_urls = {page.url for page in new_pages}
        missing = min(NEW_EVIDENCE_SLOTS, self.top_k) - sum(item.passage.url in new_urls for item in ranked)
        if missing <= 0:
            return ranked
        present = {item.passage for item in ranked}
        fresh = self.rank(question, new_pages, plan.queries, plan.hypothesis, subquestions)
        fresh = [item for item in fresh if item.passage not in present][:missing]
        return ranked[: self.top_k - len(fresh)] + fresh

    def _follow_up_evidence(self, ranked: list[RankedPassage], pool: dict[str, WikiPage]) -> list[Passage]:
        """What the follow-up planner sees: the best passages, then the lead of every article fetched so far.
        Leads name the entity a multi-step question hinges on ("Oppenheimer is a 2023 film ... directed by
        Christopher Nolan") even when the passages ranked for the full question do not."""
        evidence = [item.passage for item in ranked]
        for page in pool.values():
            lead = next((passage for passage in self.passages_for(page) if passage.section == ""), None)
            if lead is not None and lead not in evidence:
                evidence.append(lead)
        return evidence

    def _closed_book(self, question: str) -> tuple[str, int]:
        prompt = build_prompt(question, [], self.chat, self.max_sentences)
        text = self._generate(prompt, self.max_new_tokens)
        if self.chat:
            text = limit_sentences(text, self.max_sentences)
        return text, prompt_token_count(self.tokenizer, prompt, self.chat)

    # ---- the pipeline ------------------------------------------------------------------------------------
    def answer(self, question: str, use_retrieval: bool = True) -> RAGAnswer:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        if not use_retrieval:
            with _timed(timings, "generate"):
                text, prompt_tokens = self._closed_book(question)
            timings["total"] = time.perf_counter() - started
            return RAGAnswer(question, text, [], prompt_tokens, source=SOURCE_MODEL, timings=timings)

        pool: dict[str, WikiPage] = {}
        keyword_query = search_query_from_question(question)
        tried: list[str] = []
        planner_queries: list[str] = []
        traces: list[RoundTrace] = []
        best: tuple[_Attempt, list[RankedPassage]] | None = None
        ranked: list[RankedPassage] = []
        for round_number in range(1, self.max_rounds + 1):
            if round_number == 1:
                with _timed(timings, "plan"):
                    plan = self.planner.plan(question) if self.planner else SearchPlan()
                round_queries = [keyword_query, *plan.queries]
            else:
                if self.planner is None:
                    break
                with _timed(timings, "plan"):
                    plan = self.planner.follow_up(question, self._follow_up_evidence(ranked, pool), tried)
                if plan.empty:
                    break
                round_queries = plan.queries
            with _timed(timings, "fetch"):
                new_pages = self.wiki.pages_for_plan(round_queries, plan.titles, self.pages, exclude_urls=set(pool))
            if round_number > 1 and not new_pages:
                break
            pool.update((page.url, page) for page in new_pages)
            tried.extend([*plan.titles, *round_queries])
            planner_queries.extend(plan.queries)
            subquestions = [plan.subquestion]
            if round_number > 1:
                subquestions += [query for query in plan.queries if query.strip().endswith("?")][:MAX_QUESTION_QUERIES]
            with _timed(timings, "rank"):
                ranked = self.rank(question, list(pool.values()), planner_queries, plan.hypothesis, subquestions)
                if round_number > 1:
                    ranked = self._reserve_new_evidence(question, ranked, new_pages, plan, subquestions)
            attempt = self._attempt(question, ranked, timings)
            titles = [page.title for page in new_pages]
            traces.append(RoundTrace(plan, titles, ranked, attempt.answer, attempt.support, attempt.evidence))
            if attempt.found and (best is None or (attempt.support or 0.0) > (best[0].support or 0.0)):
                best = (attempt, ranked)
            if attempt.found and (attempt.support is None or attempt.support >= SUPPORT_THRESHOLD):
                break

        if best is not None and best[0].support is not None and best[0].support < UNSUPPORTED_THRESHOLD:
            best = None
        if best is not None:
            attempt, best_ranked = best
            result = RAGAnswer(
                question,
                attempt.answer,
                attempt.passages,
                attempt.prompt_tokens,
                retrieved=[item.passage for item in best_ranked],
                ranked=best_ranked,
                citations=attempt.citations,
                support=attempt.support,
                source=SOURCE_WIKIPEDIA,
            )
        else:
            passages = [item.passage for item in ranked]
            _, used, prompt_tokens = fit_prompt(
                question, passages, self.tokenizer, self.prompt_budget, self.chat, self.max_sentences
            )
            if self.fallback:
                with _timed(timings, "generate"):
                    text, _ = self._closed_book(question)
                answer, source = f"{FALLBACK_PREFIX} {text}", SOURCE_MODEL
            else:
                answer, source = NOT_FOUND, SOURCE_NONE
            result = RAGAnswer(
                question,
                answer,
                used,
                prompt_tokens,
                retrieved=[item.passage for item in ranked],
                ranked=ranked,
                source=source,
            )
        result.rounds = traces
        timings["total"] = time.perf_counter() - started
        result.timings = timings
        return result


@contextlib.contextmanager
def _timed(timings: dict[str, float], stage: str):
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - started


def default_tokenizer_dir(model_path: str) -> str | None:
    """MiniLLM checkpoints record the tokenizer they were trained with; HF models bring their own."""
    if model_path.startswith(HF_PREFIX):
        return None
    saved_config = json.loads((resolve_checkpoint(model_path) / "config.json").read_text())
    return saved_config.get("data", {}).get("tokenizer_dir")


def add_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="hf:<repo>, MiniLLM checkpoint dir or hub:<repo>:<path> (default: %(default)s)",
    )
    parser.add_argument(
        "--dtype",
        choices=sorted(HF_DTYPES),
        default="bfloat16",
        help="weights dtype for hf: models (default: %(default)s)",
    )
    parser.add_argument("--tokenizer", default=None, help="default: the tokenizer recorded in the checkpoint")
    prompt_style = parser.add_mutually_exclusive_group()
    prompt_style.add_argument(
        "--chat",
        dest="chat",
        action="store_true",
        default=None,
        help="ChatML prompt (default for sft/dpo/instruct/chat models)",
    )
    prompt_style.add_argument("--base", dest="chat", action="store_false", help="plain Question/Answer prompt")

    retrieval = parser.add_argument_group("retrieval")
    retrieval.add_argument(
        "--retriever",
        choices=["hybrid", "bm25"],
        default="hybrid",
        help="hybrid: BM25 + dense embeddings + cross-encoder reranker (default); bm25: BM25 only",
    )
    retrieval.add_argument("--encoder", default=DEFAULT_ENCODER, help="dense retrieval model (default: %(default)s)")
    retrieval.add_argument("--reranker", default=DEFAULT_RERANKER, help="reranking model (default: %(default)s)")
    retrieval.add_argument("--no-rerank", action="store_true", help="hybrid retrieval without the reranker")
    retrieval.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="passages put into the prompt")
    retrieval.add_argument("--pages", type=int, default=DEFAULT_PAGES, help="Wikipedia articles fetched per round")
    retrieval.add_argument(
        "--candidates", type=int, default=DEFAULT_CANDIDATES, help="fused candidates scored by the reranker"
    )
    retrieval.add_argument("--max-per-page", type=int, default=DEFAULT_MAX_PER_PAGE, help="passages per article")
    retrieval.add_argument("--passage-tokens", type=int, default=DEFAULT_PASSAGE_TOKENS)
    retrieval.add_argument("--overlap-tokens", type=int, default=DEFAULT_OVERLAP_TOKENS)
    retrieval.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    retrieval.add_argument("--offline", action="store_true", help="use cached Wikipedia pages only")

    reasoning = parser.add_argument_group("planning, answering and verification (chat models)")
    reasoning.add_argument("--no-planner", action="store_true", help="search with the question's keywords only")
    reasoning.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="retrieval rounds (multi-hop)")
    reasoning.add_argument("--no-verify", action="store_true", help="skip the grounding check")
    reasoning.add_argument("--no-fallback", action="store_true", help="say NOT FOUND instead of a closed-book answer")
    reasoning.add_argument("--max-sentences", type=int, default=DEFAULT_MAX_SENTENCES)
    reasoning.add_argument(
        "--token-budget",
        type=int,
        default=DEFAULT_TOKEN_BUDGET,
        help="prompt + answer tokens (capped at the model's context)",
    )
    reasoning.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    reasoning.add_argument(
        "--repetition-penalty", type=float, default=None, help="default: 1.0 for chat models, 1.15 for base models"
    )


def load_pipeline(args: argparse.Namespace) -> WikiRAG:
    model_path = args.model
    device = pick_device()
    model = load_eval_model(model_path, device, max_seq_len=args.token_budget, hf_dtype=HF_DTYPES[args.dtype])
    tokenizer = load_eval_tokenizer(model_path, args.tokenizer or default_tokenizer_dir(model_path))
    chat = args.chat if args.chat is not None else any(marker in model_path.lower() for marker in CHAT_MODEL_MARKERS)
    encoder = reranker = None
    if args.retriever == "hybrid":
        encoder = DenseEncoder(args.encoder, device)
        reranker = None if args.no_rerank else CrossEncoderReranker(args.reranker, device)
    pipeline = WikiRAG(
        model,
        tokenizer,
        device,
        WikiSource(args.cache_dir, offline=args.offline),
        chat,
        top_k=args.top_k,
        pages=args.pages,
        token_budget=args.token_budget,
        max_new_tokens=args.max_new_tokens,
        passage_tokens=args.passage_tokens,
        overlap_tokens=args.overlap_tokens,
        repetition_penalty=args.repetition_penalty,
        encoder=encoder,
        reranker=reranker,
        candidates=args.candidates,
        max_per_page=args.max_per_page,
        use_planner=not args.no_planner,
        verify=not args.no_verify,
        rounds=args.rounds,
        max_sentences=args.max_sentences,
        fallback=not args.no_fallback,
    )
    print(f"{describe_pipeline(pipeline, args)} on {device}", file=sys.stderr)
    return pipeline


def describe_pipeline(pipeline: WikiRAG, args: argparse.Namespace) -> str:
    if args.retriever == "bm25":
        retriever = "BM25"
    else:
        retriever = f"BM25 + {args.encoder} (RRF)" + ("" if args.no_rerank else f" + {args.reranker} reranker")
    stages = [
        f"`{args.model}` ({args.dtype}), {'chat' if pipeline.chat else 'base'} prompt",
        f"retrieval {retriever}, top {pipeline.top_k} passages, {pipeline.pages} pages/round",
        f"planner {'on' if pipeline.planner else 'off'}, up to {pipeline.max_rounds} rounds",
        f"verifier {'on' if pipeline.verify else 'off'}",
        f"{pipeline.token_budget}-token budget",
    ]
    return "; ".join(stages)


def source_line(result: RAGAnswer) -> str:
    if result.source == SOURCE_MODEL:
        where = "model's own knowledge (Wikipedia passages did not state it)" if result.rounds else "model only"
    elif result.source == SOURCE_NONE:
        where = "not found"
    elif result.support is None:
        where = "Wikipedia"
    else:
        status = "verified" if result.verified else "NOT verified"
        where = f"Wikipedia, {status} (support {result.support:.2f})"
    return f"Source: {where} | {len(result.rounds)} round(s) | {result.timings.get('total', 0.0):.1f} s"


def print_passages(result: RAGAnswer, show_text: bool) -> None:
    if not result.retrieved:
        print("No Wikipedia passages found; answered without retrieval.")
        return
    print(
        f"\nPassages in prompt ({len(result.passages)} of {len(result.retrieved)} retrieved, "
        f"{result.prompt_tokens} prompt tokens):"
    )
    scores = {id(item.passage): item for item in result.ranked}
    for number, passage in enumerate(result.passages, start=1):
        ranked = scores.get(id(passage))
        details = []
        if ranked is not None and ranked.rerank_score is not None:
            details.append(f"rerank {ranked.rerank_score:.2f}")
        if ranked is not None and ranked.bm25_rank is not None:
            details.append(f"bm25 #{ranked.bm25_rank}")
        if ranked is not None and ranked.dense_rank is not None:
            details.append(f"dense #{ranked.dense_rank}")
        cited = "*" if number in result.citations else " "
        suffix = f"  ({', '.join(details)})" if details else ""
        print(f" {cited}[{number}] {passage.label}  {passage.url}{suffix}")
        if show_text:
            print(f"      {' '.join(passage.text.split())}")


def print_trace(result: RAGAnswer) -> None:
    for number, trace in enumerate(result.rounds, start=1):
        print(f"\nRound {number}:")
        if trace.plan.titles or trace.plan.queries:
            print(f"  planned titles:  {trace.plan.titles}")
            print(f"  planned queries: {trace.plan.queries}")
        if trace.plan.hypothesis:
            print(f"  hypothesis:      {trace.plan.hypothesis}")
        if trace.plan.subquestion:
            print(f"  subquestion:     {trace.plan.subquestion}")
        print(f"  pages fetched:   {trace.new_pages}")
        print(f"  top passages:    {[item.passage.label for item in trace.ranked]}")
        if trace.evidence:
            print(f"  evidence:        {' '.join(trace.evidence.split())}")
        support = "" if trace.support is None else f"  (support {trace.support:.2f})"
        print(f"  model answer:    {trace.answer}{support}")
    stages = ", ".join(f"{stage} {seconds:.1f}s" for stage, seconds in result.timings.items())
    print(f"\nTimings: {stages}")


def result_to_json(result: RAGAnswer) -> dict:
    ranked = {id(item.passage): item for item in result.ranked}

    def passage_dict(number: int, passage: Passage) -> dict:
        scores = ranked.get(id(passage))  # a passage trimmed to fit the budget is a new object, without scores
        return {
            "number": number,
            "cited": number in result.citations,
            "title": passage.title,
            "section": passage.section,
            "url": passage.url,
            "text": passage.text,
            "score": scores.score if scores else None,
            "rerank_score": scores.rerank_score if scores else None,
            "bm25_rank": scores.bm25_rank if scores else None,
            "dense_rank": scores.dense_rank if scores else None,
        }

    return {
        "question": result.question,
        "answer": result.answer,
        "answer_text": result.clean_answer,
        "source": result.source,
        "support": result.support,
        "verified": result.verified,
        "citations": result.citations,
        "passages": [passage_dict(number, passage) for number, passage in enumerate(result.passages, start=1)],
        "rounds": [
            {
                "plan": asdict(trace.plan),
                "new_pages": trace.new_pages,
                "top_passages": [item.passage.label for item in trace.ranked],
                "evidence": trace.evidence,
                "answer": trace.answer,
                "support": trace.support,
            }
            for trace in result.rounds
        ],
        "prompt_tokens": result.prompt_tokens,
        "timings": result.timings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--compare", action="store_true", help="also answer without retrieval")
    parser.add_argument("--show-passages", action="store_true", help="print the passage texts")
    parser.add_argument("--trace", action="store_true", help="print each round's plan, pages and answer")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    add_pipeline_arguments(parser)
    args = parser.parse_args()

    pipeline = load_pipeline(args)
    result = pipeline.answer(args.question)
    if args.json:
        output = result_to_json(result)
        if args.compare:
            output["answer_without_retrieval"] = pipeline.answer(args.question, use_retrieval=False).answer
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return
    if args.compare:
        print(f"Without retrieval: {pipeline.answer(args.question, use_retrieval=False).answer}")
        print(f"With retrieval:    {result.answer}")
    else:
        print(result.answer)
    print(source_line(result))
    print_passages(result, args.show_passages)
    if args.trace:
        print_trace(result)


if __name__ == "__main__":
    main()
