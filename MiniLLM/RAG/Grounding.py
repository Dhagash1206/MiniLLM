"""Keep answers short, cited and checked against the passages they cite.

Citations    the model cites passages as [n]; "[1, 3]" is normalised to "[1][3]" and numbers that point at no
             passage are dropped, so every citation shown links to a real source.
Length       answers are cut to `max_sentences` sentences ("Jr.", "U.S." and initials do not end a sentence).
Evidence     the model first lists the cited facts that answer each part of the question, then writes
             "Answer:". Asked for an answer straight away it replied NOT FOUND whenever no single passage
             stated the answer: for "Who directed the film that won Best Picture at the 97th Academy Awards?"
             with "Anora won ... Best Picture" and "Directed by: Sean Baker" in two passages. Only the text
             after "Answer:" is used, cited and verified.
Abstention   "NOT FOUND" (or a refusal without citations) means the passages lacked the answer, which
             triggers another retrieval round instead of an answer.
Verification the generator itself judges whether the passages in the prompt state the answer (faithfulness):
             one forward pass, support = P(Yes) / (P(Yes) + P(No)) for the next token. An answer that the
             passages do not support is retried with more retrieval and, failing that, flagged. Whether the
             cited passages hold the answer is measured separately (Compare.py, "citation hit").
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import torch

from MiniLLM.Evaluation.EvalUtils import autocast_context
from MiniLLM.Evaluation.TextGeneration import format_prompt

NOT_FOUND = "NOT FOUND"
ANSWER_MARKER = re.compile(r"^[ \t*_#]*answer[ \t*_]*:[ \t*_]*", re.IGNORECASE | re.MULTILINE)
EVIDENCE_MARKER = re.compile(r"^[ \t*_#]*evidence[ \t*_]*:[ \t*_]*", re.IGNORECASE)
CITATION_GROUP = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
CITATION = re.compile(r"\[(\d+)\]")
CITATIONS_WITH_SPACE = re.compile(r"\s*(?:\[\d+\])+")
REFUSAL = re.compile(
    r"\b(?:passages?|context|text|sources?)\b[^.]{0,40}\b(?:do|does|did)\s+not\s+"
    r"(?:contain|state|mention|say|provide|include|specify|give)",
    re.IGNORECASE,
)
ABBREVIATIONS = frozenset(
    """
    jr sr dr mr mrs ms st mt ft vs etc no nos inc ltd co corp gen col lt sgt capt rev prof approx est ca fig vol
""".split()
)
SENTENCE_END = re.compile(r"[.!?](?:\s*\[\d+\])*(?=\s+[\"'“(\[]?[A-Z0-9]|\s*$)")
VERIFY_PROMPT = (
    "Passages:\n{passages}\n\n"
    "Question: {question}\n"
    "Proposed answer: {answer}\n\n"
    "Do the passages state the proposed answer to the question? Reply with Yes or No."
)


def split_evidence(reply: str) -> tuple[str, str]:
    """(evidence, answer) from an "Evidence: ... Answer: ..." reply; the last "Answer:" line starts the answer.
    A reply without the marker is all answer, so short replies and other prompt formats still work."""
    markers = list(ANSWER_MARKER.finditer(reply))
    if not markers:
        return "", reply.strip()
    evidence = EVIDENCE_MARKER.sub("", reply[: markers[-1].start()], count=1).strip()
    return evidence, reply[markers[-1].end() :].strip()


def normalize_citations(text: str) -> str:
    return CITATION_GROUP.sub(lambda match: "".join(f"[{n}]" for n in re.findall(r"\d+", match.group(1))), text)


def cited_numbers(text: str) -> list[int]:
    return list(dict.fromkeys(int(number) for number in CITATION.findall(text)))


def drop_invalid_citations(text: str, passage_count: int) -> str:
    return CITATION.sub(lambda match: match.group(0) if 1 <= int(match.group(1)) <= passage_count else "", text)


def strip_citations(text: str) -> str:
    return " ".join(CITATIONS_WITH_SPACE.sub("", text).split())


def is_not_found(answer: str) -> bool:
    text = answer.strip().strip("*_ ").upper()
    if text.startswith(NOT_FOUND) or text in {"UNKNOWN", "I DON'T KNOW."}:
        return True
    # An answer cites what it found; without citations, the sentinel anywhere ("Based on the passages: NOT
    # FOUND.") or a refusal phrase means the passages lacked the answer.
    return not cited_numbers(answer) and (NOT_FOUND in answer or bool(REFUSAL.search(answer)))


def split_sentences(text: str) -> list[str]:
    sentences, start = [], 0
    for match in SENTENCE_END.finditer(text):
        before = text[start : match.start()].rsplit(None, 1)
        last_word = before[-1].lower().strip("(\"'") if before else ""
        is_initial = len(last_word) == 1 and last_word.isalpha()
        if match.group(0)[0] == "." and (last_word in ABBREVIATIONS or is_initial or "." in last_word):
            continue  # "Edwin E. Aldrin", "Jr.", "U.S." do not end a sentence
        sentences.append(text[start : match.end()].strip())
        start = match.end()
    if text[start:].strip():
        sentences.append(text[start:].strip())
    return sentences


def limit_sentences(text: str, max_sentences: int) -> str:
    return " ".join(split_sentences(text)[:max_sentences]) if max_sentences > 0 else text


def next_token_logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Logits for the token after input_ids (batch of 1). HF models compute only the last position, so a long
    prompt does not materialise a [length x 150k-vocabulary] tensor."""
    hf_model = getattr(model, "hf_model", None)
    if hf_model is not None:
        return hf_model(input_ids=input_ids, logits_to_keep=1).logits[0, -1].float()
    return model(input_ids)[0][0, -1].float()


def answer_token_ids(tokenizer, words: Sequence[str]) -> list[int]:
    ids = set()
    for word in words:
        encoded = tokenizer.encode(word, add_special_tokens=False)
        if encoded:
            ids.add(encoded[0])
    return sorted(ids)


@torch.no_grad()
def support_probability(
    model, tokenizer, device: torch.device, question: str, answer: str, passages_text: str
) -> float:
    """P(the passages state the answer), from the model's Yes/No next-token probabilities."""
    prompt = VERIFY_PROMPT.format(passages=passages_text, question=question, answer=strip_citations(answer))
    input_ids = tokenizer.encode(format_prompt(tokenizer, prompt, chat=True), add_special_tokens=False)
    input_ids = input_ids[-model.config.max_seq_len :]
    with autocast_context(device):
        logits = next_token_logits(model, torch.tensor([input_ids], device=device))
    probabilities = torch.softmax(logits, dim=-1)
    yes = probabilities[answer_token_ids(tokenizer, ["Yes", "yes", " Yes"])].sum().item()
    no = probabilities[answer_token_ids(tokenizer, ["No", "no", " No"])].sum().item()
    return yes / (yes + no) if yes + no > 0 else 0.5
