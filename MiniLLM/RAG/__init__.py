"""Retrieval-augmented generation for MiniLLM: Wikipedia, hybrid retrieval, cited and verified answers.

WikiSource.py  search the Wikipedia API, fetch articles via the parse API, cache them on disk
WikiRender.js  article markup to text that keeps tables (one labelled row per line) and infoboxes (Node.js)
Chunker.py     split pages into small overlapping passages, measured with the generator's tokenizer
BM25.py        from-scratch BM25 ranking
Encoders.py    dense bi-encoder (bge-small) and cross-encoder reranker (bge-reranker-base)
Retriever.py   hybrid ranking: BM25 + dense, reciprocal rank fusion, reranking, per-article cap
Planner.py     the generator plans titles, searches and a hypothetical answer; follow-ups for multi-hop
Grounding.py   citations, sentence limit, NOT FOUND detection, self-verification of support
Answer.py      the multi-round pipeline and CLI
Compare.py     accuracy with and without retrieval, by question type, with citation and grounding metrics
"""
