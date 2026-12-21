"""Neural retrieval models: a bi-encoder for dense retrieval and a cross-encoder for reranking.

DenseEncoder          BAAI/bge-small-en-v1.5 (33M): question and passages are embedded separately, so passage
                      vectors are computed once and cached; cosine similarity finds paraphrases BM25 misses
                      ("second person to walk on the Moon" vs "Aldrin followed Armstrong onto the surface").
CrossEncoderReranker  BAAI/bge-reranker-base (278M): reads question and passage together, so it judges whether
                      the passage answers the question, not just whether they share words. Too slow for every
                      passage, so it only reorders the few dozen candidates the cheap retrievers agree on.

Both load with plain transformers (no sentence-transformers dependency).
"""

from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as F

DEFAULT_ENCODER = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER = "BAAI/bge-reranker-base"
# bge v1.5 retrieval convention: queries get this instruction, passages do not.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _text_key(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def default_dtype(device: torch.device) -> torch.dtype:
    """Half precision on GPUs halves memory next to a 4B generator; scores barely move. CPUs stay in fp32."""
    return torch.float16 if device.type in ("cuda", "mps") else torch.float32


class DenseEncoder:
    def __init__(
        self,
        model_name: str = DEFAULT_ENCODER,
        device: torch.device | None = None,
        batch_size: int = 32,
        max_length: int = 512,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
        dtype: torch.dtype | None = None,
    ):
        from transformers import AutoModel, AutoTokenizer

        self.device = device or torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = dtype or default_dtype(self.device)
        self.model = AutoModel.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.batch_size, self.max_length, self.query_instruction = batch_size, max_length, query_instruction
        self._cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def _embed(self, texts: list[str]) -> torch.Tensor:
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(
                texts[start : start + self.batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**batch).last_hidden_state
            vectors.append(F.normalize(hidden[:, 0].float(), dim=-1).cpu())  # bge pools with the CLS token
        return torch.cat(vectors) if vectors else torch.empty(0, 0)

    def encode_queries(self, queries: list[str]) -> torch.Tensor:
        return self._embed([self.query_instruction + query for query in queries])

    def encode_passages(self, passages: list[str]) -> torch.Tensor:
        """Unit vectors, one row per passage. Seen passages come from an in-memory cache."""
        missing = list(dict.fromkeys(text for text in passages if _text_key(text) not in self._cache))
        if missing:
            for text, vector in zip(missing, self._embed(missing)):
                self._cache[_text_key(text)] = vector
        if not passages:
            return torch.empty(0, 0)
        return torch.stack([self._cache[_text_key(text)] for text in passages])


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER,
        device: torch.device | None = None,
        batch_size: int = 16,
        max_length: int = 512,
        dtype: torch.dtype | None = None,
    ):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device or torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = dtype or default_dtype(self.device)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=dtype)
        self.model = self.model.to(self.device).eval()
        self.batch_size, self.max_length = batch_size, max_length

    @torch.no_grad()
    def scores(self, query: str, passages: list[str]) -> list[float]:
        """Relevance of each passage to the query as a probability (sigmoid of the reranker logit)."""
        scores: list[float] = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start : start + self.batch_size]
            inputs = self.tokenizer(
                [query] * len(batch),
                batch,
                padding=True,
                truncation="only_second",
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**inputs).logits.view(-1).float()
            scores.extend(torch.sigmoid(logits).cpu().tolist())
        return scores
