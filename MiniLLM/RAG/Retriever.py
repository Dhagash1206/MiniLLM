"""Hybrid passage ranking: several cheap rankings fused for recall, then a cross-encoder for precision.

1. Rankings   BM25 for the question (lead sections boosted) and for each planner query; dense cosine similarity
              for the question and for the planner's hypothetical answer sentence (HyDE: a guessed answer
              looks more like the passage that states it than the question does). Sub-questions of a
              multi-step question ("What is the capital of Switzerland?") get BM25 and dense rankings too.
2. Fusion     weighted reciprocal rank fusion, score(p) = sum over rankings of weight / (k + rank of p). It needs
              no score calibration between BM25 and cosine, and a passage near the top of any ranking survives.
              The question's (and sub-questions') rankings weigh 1, the planner's keyword queries and
              hypothesis 0.5: they are recall hints, and six of them must not outvote the question itself.
              The question's own top BM25 and dense hits always reach the reranker (anchors).
3. Reranking  the top `candidates` fused passages are scored by the cross-encoder against the question and
              each sub-question; a passage keeps its best score, so the passage answering the second step
              ranks high although it never mentions the first.
4. Final      the reranker's order fused once more (RRF, weight 2) with each passage's best question-level
              dense and BM25 ranks (weight 1 each). bge-reranker-base rated "Nominee: Donald Trump ..." rows of
              the 2025 Nobel Peace Prize nominations table 0.98 but the lead stating the winner only 0.64,
              while dense retrieval ranked that lead first: one fooled ranker must not bury the obvious passage.
5. Selection  best first, at most `max_per_section` passages per article section (one big table cannot fill
              the prompt) and `max_per_page` per article, at most `top_k` in total.

Without an encoder or reranker the matching steps are skipped, so BM25 alone still works (and is what the
offline tests and the from-scratch MiniLLM path use).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from MiniLLM.RAG.BM25 import BM25
from MiniLLM.RAG.Chunker import Passage

DEFAULT_CANDIDATES = 50
DEFAULT_MAX_PER_PAGE = 3
DEFAULT_MAX_PER_SECTION = 2
RRF_K = 60  # the constant from the original RRF paper (Cormack et al., 2009); damps the very top ranks
QUESTION_WEIGHT = 1.0
HINT_WEIGHT = 0.5
RERANK_WEIGHT = 2.0
ANCHORS_PER_RANKING = 10
# Wikipedia leads summarise an article's key facts (who, what, where, when), so lead passages get a bonus over
# body passages that merely repeat the query words, e.g. the "Pride and Prejudice" lead naming Jane Austen.
LEAD_SECTION_BOOST = 1.5


@dataclass(frozen=True)
class RankedPassage:
    passage: Passage
    score: float  # what the final order is sorted by (a fused RRF score)
    bm25_rank: int | None = None  # 1-based rank in the question's BM25 ranking (None: no shared word)
    dense_rank: int | None = None  # 1-based rank by cosine similarity to the question
    rerank_score: float | None = None  # cross-encoder probability (best over question and sub-questions)


def passage_document(passage: Passage) -> str:
    """What every ranker sees: title and section count too ("Canberra" should match the Canberra lead)."""
    return f"{passage.label}: {' '.join(passage.text.split())}"


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = RRF_K, weights: Sequence[float] | None = None
) -> dict[int, float]:
    fused: dict[int, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights or [1.0] * len(rankings)):
        for rank, index in enumerate(ranking, start=1):
            fused[index] += weight / (k + rank)
    return dict(fused)


def ranking_from_scores(scores: Sequence[float], limit: int, positive_only: bool = False) -> list[int]:
    indices = [index for index, score in enumerate(scores) if score > 0 or not positive_only]
    return sorted(indices, key=lambda index: (-scores[index], index))[:limit]


class HybridRetriever:
    def __init__(
        self,
        encoder=None,
        reranker=None,
        candidates: int = DEFAULT_CANDIDATES,
        max_per_page: int = DEFAULT_MAX_PER_PAGE,
        lead_boost: float = LEAD_SECTION_BOOST,
        rrf_k: int = RRF_K,
        max_per_section: int = DEFAULT_MAX_PER_SECTION,
    ):
        self.encoder, self.reranker = encoder, reranker
        self.candidates, self.max_per_page, self.lead_boost, self.rrf_k = candidates, max_per_page, lead_boost, rrf_k
        self.max_per_section = max_per_section

    def rank(
        self,
        question: str,
        passages: Sequence[Passage],
        top_k: int,
        extra_queries: Sequence[str] = (),
        hypothesis: str = "",
        subquestions: Sequence[str] = (),
    ) -> list[RankedPassage]:
        if not passages:
            return []
        subquestions = [
            text for text in dict.fromkeys(subquestions) if text.strip() and text.strip().lower() != question.lower()
        ]
        questions = [question, *subquestions]
        hints = [
            text
            for text in dict.fromkeys((*extra_queries, hypothesis))
            if text.strip() and text.strip().lower() not in {q.lower() for q in questions}
        ]
        documents = [passage_document(passage) for passage in passages]
        rankings: list[list[int]] = []
        weights: list[float] = []
        anchors: list[int] = []
        # Best rank of each passage for the question or any sub-question, per retriever (for the final fusion).
        best_bm25: dict[int, int] = {}
        best_dense: dict[int, int] = {}

        def add(ranking: list[int], weight: float, best: dict[int, int] | None) -> None:
            rankings.append(ranking[: max(self.candidates, ANCHORS_PER_RANKING)])  # anchors need a fused score
            weights.append(weight)
            if best is not None:  # a question-level ranking: anchors, and tracked for the final fusion
                anchors.extend(ranking[:ANCHORS_PER_RANKING])
                for rank, index in enumerate(ranking, start=1):
                    best[index] = min(best.get(index, rank), rank)

        bm25 = BM25(documents)
        question_scores = [
            score * (self.lead_boost if passage.section == "" else 1.0)
            for score, passage in zip(bm25.scores(question), passages)
        ]
        question_bm25 = ranking_from_scores(question_scores, len(passages), positive_only=True)
        add(question_bm25, QUESTION_WEIGHT, best_bm25)
        for text in subquestions:
            add(ranking_from_scores(bm25.scores(text), len(passages), positive_only=True), QUESTION_WEIGHT, best_bm25)
        for text in hints:
            add(ranking_from_scores(bm25.scores(text), len(passages), positive_only=True), HINT_WEIGHT, None)

        question_dense: list[int] = []
        if self.encoder is not None:
            passage_vectors = self.encoder.encode_passages(documents)
            for number, vector in enumerate(self.encoder.encode_queries(questions)):
                ranking = ranking_from_scores((passage_vectors @ vector).tolist(), len(passages))
                if number == 0:
                    question_dense = ranking
                add(ranking, QUESTION_WEIGHT, best_dense)
            if hypothesis.strip():
                # A hypothetical answer is a passage-like text, so it is embedded as a passage (no instruction).
                hypothesis_similarity = passage_vectors @ self.encoder.encode_passages([hypothesis])[0]
                add(ranking_from_scores(hypothesis_similarity.tolist(), len(passages)), HINT_WEIGHT, None)

        fused = reciprocal_rank_fusion(rankings, self.rrf_k, weights)
        candidate_indices = list(dict.fromkeys(anchors))
        for index in sorted(fused, key=lambda index: (-fused[index], index)):
            if len(candidate_indices) >= self.candidates:
                break
            if index not in candidate_indices:
                candidate_indices.append(index)

        final = {index: fused[index] for index in candidate_indices}
        rerank_scores: dict[int, float] = {}
        if self.reranker is not None and candidate_indices:
            texts = [documents[index] for index in candidate_indices]
            best = self.reranker.scores(question, texts)
            for subquestion in subquestions:
                best = [max(old, new) for old, new in zip(best, self.reranker.scores(subquestion, texts))]
            rerank_scores = dict(zip(candidate_indices, best))
            reranked = sorted(candidate_indices, key=lambda index: (-rerank_scores[index], index))
            final = {}
            for rank, index in enumerate(reranked, start=1):
                final[index] = RERANK_WEIGHT / (self.rrf_k + rank)
                for best_ranks in (best_dense, best_bm25):
                    if index in best_ranks:
                        final[index] += QUESTION_WEIGHT / (self.rrf_k + best_ranks[index])
        candidate_indices.sort(key=lambda index: (-final[index], index))

        bm25_rank = {index: rank for rank, index in enumerate(question_bm25, start=1)}
        dense_rank = {index: rank for rank, index in enumerate(question_dense, start=1)}
        selected: list[RankedPassage] = []
        per_page: dict[str, int] = defaultdict(int)
        per_section: dict[tuple[str, str], int] = defaultdict(int)
        for index in candidate_indices:
            passage = passages[index]
            section = (passage.url, passage.section)
            if per_page[passage.url] >= self.max_per_page or per_section[section] >= self.max_per_section:
                continue
            per_page[passage.url] += 1
            per_section[section] += 1
            selected.append(
                RankedPassage(
                    passage, final[index], bm25_rank.get(index), dense_rank.get(index), rerank_scores.get(index)
                )
            )
            if len(selected) == top_k:
                break
        return selected
