"""Query planning: the generator model decides what to look up before (and between) retrieval rounds.

Keyword search on the raw question is brittle: "second person to walk on the Moon" matched a novel called
"Dead Man's Walk" and missed Apollo 11. The model already knows roughly where an answer lives, so it proposes
  titles      Wikipedia articles likely to state the answer: the question's subject ("List of Apollo
              astronauts") and each answer the model suspects ("Buzz Aldrin"), whose own article usually
              confirms or refutes it ("he was the second person to walk on the Moon")
  queries     short keyword searches
  hypothesis  a sentence the answering passage might contain, used for dense retrieval (HyDE). It may be
              wrong; it only steers retrieval and never reaches the answer.
For a multi-step question ("capital of the country that hosted Eurovision 2025") one round is not enough, so
`follow_up` shows the model what was found and asks for the next lookup (Eurovision 2025 -> Basel,
Switzerland -> "Switzerland" / "Bern") and for the sub-question still open ("What is the capital of
Switzerland?"). The retriever ranks round-2 passages against it as well as against the original question, which
the "Bern" passage alone does not answer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from MiniLLM.RAG.Chunker import Passage

MAX_TITLES = 4
MAX_QUERIES = 3
MAX_ITEM_CHARACTERS = 120
FOLLOW_UP_PASSAGE_CHARACTERS = 300
FOLLOW_UP_PASSAGES = 10  # the top-ranked passages followed by the leads of the articles fetched so far
JSON_SHAPE = '{"titles": ["..."], "queries": ["..."], "hypothesis": "..."}'
FOLLOW_UP_SHAPE = '{"titles": ["..."], "queries": ["..."], "hypothesis": "...", "subquestion": "..."}'
PLAN_PROMPT = (
    "You plan English Wikipedia lookups for a question-answering system.\n\n"
    "Question: {question}\n\n"
    "Reply with only a JSON object, {shape}, where\n"
    "- titles: up to 4 exact English Wikipedia article titles: the article on the question's subject (an event, "
    "list or topic) and the article on each likely answer (guesses are fine; the articles will confirm them);\n"
    "- queries: up to 3 short keyword searches (2-6 words);\n"
    "- hypothesis: one sentence that an article answering the question might contain (a guess is fine)."
)
FOLLOW_UP_PROMPT = (
    "You plan English Wikipedia lookups for a question-answering system. The passages found so far do not "
    "fully answer the question. Plan the next lookups: for a multi-step question, look up the person, place "
    "or thing the passages lead to; otherwise try different articles, including the article on each likely "
    "answer.\n\n"
    "Question: {question}\n\n"
    "Passages found so far:\n{passages}\n\n"
    "Already looked up: {tried}\n\n"
    "Reply with only a JSON object, {shape}, with up to 4 new titles, up to 3 new queries, a hypothesis, and "
    "the subquestion still to answer (for a multi-step question the next step, such as "
    '"When was Bram Stoker born?" once the passages show he wrote Dracula; otherwise the question itself).'
)

Generate = Callable[[str, int], str]  # (prompt, max_new_tokens) -> completion


@dataclass
class SearchPlan:
    titles: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    hypothesis: str = ""
    subquestion: str = ""

    @property
    def empty(self) -> bool:
        return not (self.titles or self.queries)


def _clean_items(value, tried: set[str], limit: int) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        item = " ".join(item.split()).strip(" \"'")
        if item and len(item) <= MAX_ITEM_CHARACTERS and item.lower() not in tried:
            tried.add(item.lower())
            items.append(item)
    return items[:limit]


def _clean_text(value) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def parse_plan(text: str, already_tried: Sequence[str] = ()) -> SearchPlan:
    """The first JSON object in the completion (code fences and chatter around it are ignored). Items already
    tried, duplicates and over-long items are dropped. Anything unparsable gives an empty plan."""
    text = re.sub(r"```(?:json)?", "", text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            data, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            tried = {item.lower() for item in already_tried}
            return SearchPlan(
                titles=_clean_items(data.get("titles"), tried, MAX_TITLES),
                queries=_clean_items(data.get("queries"), tried, MAX_QUERIES),
                hypothesis=_clean_text(data.get("hypothesis")),
                subquestion=_clean_text(data.get("subquestion")),
            )
    return SearchPlan()


def follow_up_passages(passages: Sequence[Passage]) -> str:
    lines = []
    for number, passage in enumerate(passages[:FOLLOW_UP_PASSAGES], start=1):
        text = " ".join(passage.text.split())
        if len(text) > FOLLOW_UP_PASSAGE_CHARACTERS:
            text = text[:FOLLOW_UP_PASSAGE_CHARACTERS].rsplit(" ", 1)[0] + " ..."
        lines.append(f"[{number}] {passage.label}: {text}")
    return "\n".join(lines) or "(none)"


class QueryPlanner:
    def __init__(self, generate: Generate, max_new_tokens: int = 160):
        self.generate, self.max_new_tokens = generate, max_new_tokens

    def plan(self, question: str) -> SearchPlan:
        return parse_plan(self.generate(PLAN_PROMPT.format(question=question, shape=JSON_SHAPE), self.max_new_tokens))

    def follow_up(self, question: str, passages: Sequence[Passage], tried: Sequence[str]) -> SearchPlan:
        prompt = FOLLOW_UP_PROMPT.format(
            question=question,
            passages=follow_up_passages(passages),
            tried="; ".join(tried) or "(nothing)",
            shape=FOLLOW_UP_SHAPE,
        )
        return parse_plan(self.generate(prompt, self.max_new_tokens), already_tried=tried)
