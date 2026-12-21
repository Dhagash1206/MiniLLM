"""Tests for the advanced RAG stages: HTML tables, the parse API, hybrid ranking, planning, grounding, multi-hop.

All offline: fake Wikipedia API, fake encoder/reranker/generator, and a tiny random model where a real forward
pass is needed. No model is downloaded.
"""

import argparse
import json
import re

import pytest
import torch

from MiniLLM.Config import ModelConfig
from MiniLLM.Data.Tokenizer import load_tokenizer
from MiniLLM.Model import Transformer
from MiniLLM.RAG import Answer
from MiniLLM.RAG.Answer import (
    FALLBACK_PREFIX,
    SOURCE_MODEL,
    SOURCE_NONE,
    SOURCE_WIKIPEDIA,
    WikiRAG,
    add_pipeline_arguments,
    build_prompt,
    format_passages,
    result_to_json,
    source_line,
)
from MiniLLM.RAG.Chunker import Passage
from MiniLLM.RAG.Grounding import (
    NOT_FOUND,
    cited_numbers,
    drop_invalid_citations,
    is_not_found,
    limit_sentences,
    normalize_citations,
    split_evidence,
    split_sentences,
    strip_citations,
    support_probability,
)
from MiniLLM.RAG.Planner import PLAN_PROMPT, QueryPlanner, SearchPlan, parse_plan
from MiniLLM.RAG.Retriever import HybridRetriever, RankedPassage, reciprocal_rank_fusion
from MiniLLM.RAG.WikiSource import PAGE_FORMAT, WikiPage, WikiSource, cache_filename, render_page

MOONWALKERS_HTML = """
<div class="hatnote">For the film, see elsewhere.</div>
<table class="infobox"><tr><th>Mission</th><td>Apollo program</td></tr>
<tr><th>Moonwalkers</th><td>12<sup class="reference">[1]</sup></td></tr></table>
<p>Twelve men walked on the Moon.<sup class="reference">[2]</sup></p>
<h2>Moonwalkers<span class="mw-editsection">[edit]</span></h2>
<table class="wikitable"><caption>Apollo astronauts who walked on the Moon</caption>
<tr><th>No.</th><th>Name</th><th>Age at<br>first step</th><th>Mission</th></tr>
<tr><td>1</td><td>Neil Armstrong</td><td>38</td><td rowspan="2">Apollo 11</td></tr>
<tr><td>2</td><td><span class="sortkey">Aldrin, Buzz</span>Buzz Aldrin</td><td>39</td></tr>
<tr><td>3</td><td colspan="2">Pete Conrad (age unknown)</td><td>Apollo 12</td></tr>
</table>
<h2>References</h2><div class="reflist"><ol><li>A source</li></ol></div>
"""


# ---- WikiRender.js -------------------------------------------------------------------------------------------
def test_html_tables_become_labelled_rows_and_infobox_becomes_key_facts():
    text = render_page(MOONWALKERS_HTML)
    assert "For the film" not in text and "[1]" not in text and "[edit]" not in text and "Aldrin, Buzz" not in text
    assert text.startswith("Twelve men walked on the Moon.")
    assert "== Key facts ==\nMission: Apollo program\nMoonwalkers: 12" in text
    assert "Apollo astronauts who walked on the Moon:" in text
    # Every row is self-contained: rowspans repeat the mission, <br> in a header is one label.
    # Order columns get the ordinal word, so "the second person" can match row 2.
    assert "No.: 2 (second); Name: Buzz Aldrin; Age at first step: 39; Mission: Apollo 11" in text
    assert "No.: 3 (third); Name: Pete Conrad (age unknown); Mission: Apollo 12" in text  # colspan listed once
    assert text.index("== Key facts ==") < text.index("== Moonwalkers ==")


# ---- WikiSource ----------------------------------------------------------------------------------------------
def fake_wikipedia(pages: dict[str, str], search_hits: dict[str, list[str]], calls: list, disambiguation=()):
    def fake_api(url, params):
        calls.append(params)
        if params.get("list") == "search":
            return {"query": {"search": [{"title": title} for title in search_hits.get(params["srsearch"], [])]}}
        title = params["page"]
        if title not in pages:
            return {"error": {"code": "missingtitle"}}
        properties = {"disambiguation": ""} if title in disambiguation else {}
        return {"parse": {"title": title, "text": pages[title], "properties": properties}}

    return fake_api


def test_wiki_source_parses_html_skips_disambiguation_and_upgrades_old_cache(tmp_path):
    calls: list = []
    api = fake_wikipedia(
        {"Apollo": MOONWALKERS_HTML, "Mercury": "<p>Mercury may refer to:</p>"},
        {"Apolo program": ["Apollo"]},
        calls,
        disambiguation={"Mercury"},
    )
    wiki = WikiSource(tmp_path, fetch_json=api, min_seconds_between_requests=0)
    page = wiki.page("Apollo")
    assert page.url == "https://en.wikipedia.org/wiki/Apollo" and "No.: 2 (second); Name: Buzz Aldrin" in page.text
    assert wiki.page("Mercury") is None
    assert wiki.page("Nowhere") is None
    # A title guessed by a model that does not exist falls back to the best search hit.
    assert wiki.page_or_closest("Apolo program").title == "Apollo"

    # Pages cached by the old extracts-based version (no tables) are re-fetched online, used as-is offline.
    legacy = tmp_path / "pages" / cache_filename("Apollo")
    legacy.write_text(json.dumps({"title": "Apollo", "url": page.url, "text": "old text"}), encoding="utf-8")
    assert WikiSource(tmp_path, offline=True).page("Apollo").text == "old text"
    assert "Buzz Aldrin" in wiki.page("Apollo").text
    record = json.loads(legacy.read_text(encoding="utf-8"))
    assert record["format"] == PAGE_FORMAT and record["html"] == MOONWALKERS_HTML

    # A page rendered by an older renderer is re-rendered from its cached HTML, without the network.
    record.update(format="html-v0", text="stale rendering")
    legacy.write_text(json.dumps(record), encoding="utf-8")
    calls.clear()
    offline = WikiSource(tmp_path, offline=True)
    assert "No.: 2 (second); Name: Buzz Aldrin" in offline.page("Apollo").text and calls == []
    assert json.loads(legacy.read_text(encoding="utf-8"))["format"] == PAGE_FORMAT


def test_pages_for_plan_takes_titles_first_then_interleaves_queries(tmp_path):
    calls: list = []
    pages = {title: f"<p>{title} text.</p>" for title in ["T", "A1", "A2", "B1", "B2"]}
    api = fake_wikipedia(pages, {"query a": ["A1", "A2", "T"], "query b": ["B1", "B2"]}, calls)
    wiki = WikiSource(tmp_path, fetch_json=api, min_seconds_between_requests=0)
    found = wiki.pages_for_plan(["query a", "query b", "query a"], ["T"], limit=4)
    assert [page.title for page in found] == ["T", "A1", "B1", "A2"]
    excluded = wiki.pages_for_plan(["query b"], [], limit=4, exclude_urls={found[2].url})
    assert [page.title for page in excluded] == ["B2"]


# ---- Hybrid retrieval ----------------------------------------------------------------------------------------
def test_reciprocal_rank_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([[0, 1, 2], [1, 0], [1]], k=60)
    assert max(fused, key=fused.get) == 1
    assert fused[2] == pytest.approx(1 / 63)
    weighted = reciprocal_rank_fusion([[0, 1], [1, 0], [1, 0]], k=60, weights=[1.0, 0.25, 0.25])
    assert max(weighted, key=weighted.get) == 0  # two half-hearted hints do not outvote the question


def test_planner_hints_cannot_push_the_questions_own_hits_out():
    # 30 passages that match only the (wrong) hints, and one that matches only the question.
    passages = [Passage(f"Decoy {n}", "", f"u/{n}", "cowboy novel walk") for n in range(30)]
    passages.append(Passage("Buzz Aldrin", "", "u/aldrin", "Aldrin was the second person on the Moon."))
    reranker = FakeReranker("buzz aldrin")
    retriever = HybridRetriever(FakeEncoder(), reranker, candidates=5, max_per_page=1)
    ranked = retriever.rank(
        "Who was the second person on the Moon?",
        passages,
        top_k=1,
        extra_queries=["cowboy novel", "novel walk", "cowboy walk"],
        hypothesis="A cowboy novel about a walk.",
    )
    assert ranked[0].passage.title == "Buzz Aldrin" and ranked[0].rerank_score == 0.9


VOCABULARY = ["moon", "walk", "second", "aldrin", "armstrong", "novel", "cowboy", "capital", "bern", "apollo"]


class FakeEncoder:
    """Bag-of-words vectors over a fixed vocabulary: enough to make dense ranking differ from BM25."""

    def __init__(self):
        self.encoded: list[str] = []

    def _vector(self, text: str) -> torch.Tensor:
        words = re.findall(r"\w+", text.lower())
        vector = torch.tensor([float(sum(word.startswith(term) for word in words)) for term in VOCABULARY]) + 1e-3
        return vector / vector.norm()

    def encode_passages(self, texts):
        self.encoded.extend(texts)
        return torch.stack([self._vector(text) for text in texts])

    def encode_queries(self, texts):
        return torch.stack([self._vector(text) for text in texts])


class FakeReranker:
    """Scores a passage by whether it names the answer, as a perfect cross-encoder would."""

    def __init__(self, answer: str):
        self.answer, self.calls = answer.lower(), 0

    def scores(self, query, passages):
        self.calls += 1
        return [0.9 if self.answer in passage.lower() else 0.1 for passage in passages]


def moon_passages() -> list[Passage]:
    return [
        Passage("Dead Man's Walk", "", "u/novel", "Dead Man's Walk is a western novel; a cowboy takes a second walk."),
        Passage("Apollo 11", "", "u/apollo", "Apollo 11 landed on the Moon; Armstrong stepped out first."),
        Passage("Apollo 11", "Surface", "u/apollo", "Aldrin joined him on the surface about 19 minutes later."),
        Passage("Apollo 11", "Return", "u/apollo", "The crew splashed down in the Pacific; the Moon walk ended."),
        Passage("Buzz Aldrin", "", "u/aldrin", "Buzz Aldrin was the second person to walk on the Moon."),
    ]


def test_hybrid_retriever_fuses_reranks_and_caps_pages():
    passages = moon_passages()
    question = "Who was the second person to walk on the Moon?"
    reranker = FakeReranker("buzz aldrin")
    retriever = HybridRetriever(FakeEncoder(), reranker, candidates=10, max_per_page=1)
    ranked = retriever.rank(question, passages, top_k=3, extra_queries=["Buzz Aldrin"], hypothesis="Aldrin second")
    assert reranker.calls == 1
    assert ranked[0].passage.title == "Buzz Aldrin" and ranked[0].rerank_score == 0.9
    assert ranked[0].bm25_rank is not None and ranked[0].dense_rank is not None
    assert [item.passage.url for item in ranked].count("u/apollo") == 1  # max_per_page
    assert len(ranked) == 3

    bm25_only = HybridRetriever().rank(question, passages, top_k=5)
    assert all(item.rerank_score is None and item.dense_rank is None for item in bm25_only)
    assert HybridRetriever().rank(question, [], top_k=3) == []


class QuestionAwareReranker:
    """Relevant only when the query and the passage are about the same thing, like a real cross-encoder."""

    def scores(self, query, passages):
        if "switzerland" in query.lower():
            return [0.95 if "bern" in passage.lower() else 0.05 for passage in passages]
        return [0.9 if "eurovision" in passage.lower() else 0.05 for passage in passages]


def test_subquestions_bring_the_second_hop_passage_into_the_top_k():
    passages = [
        Passage("Eurovision Song Contest 2025", "", "u/esc", "The Eurovision Song Contest 2025 was held in Basel."),
        Passage("Eurovision Song Contest 2025", "Winner", "u/esc", "Austria won Eurovision 2025."),
        Passage("Switzerland", "", "u/ch", "Bern is the federal city of the country."),
    ]
    question = "What is the capital of the country that hosted the Eurovision Song Contest 2025?"
    retriever = HybridRetriever(FakeEncoder(), QuestionAwareReranker(), candidates=10)
    assert [item.passage.url for item in retriever.rank(question, passages, top_k=2)] == ["u/esc", "u/esc"]
    ranked = retriever.rank(question, passages, top_k=2, subquestions=["What is the capital of Switzerland?"])
    assert [item.passage.url for item in ranked] == ["u/ch", "u/esc"]
    assert [item.rerank_score for item in ranked] == [0.95, 0.9]  # each passage keeps its best score
    # A sub-question that only repeats the question adds nothing.
    repeated = retriever.rank(question, passages, top_k=2, subquestions=[question.upper(), " "])
    assert [item.passage.url for item in repeated] == ["u/esc", "u/esc"]


# ---- Planner -------------------------------------------------------------------------------------------------
def test_parse_plan_is_robust_to_chatter_fences_and_repeats():
    plan = parse_plan(
        'Sure!\n```json\n{"titles": ["Buzz Aldrin", "buzz aldrin", 7, "' + "x" * 200 + '"], '
        '"queries": "second moonwalker", "hypothesis": "Aldrin  was second."}\n```\nHope this helps {'
    )
    assert plan.titles == ["Buzz Aldrin"] and plan.queries == ["second moonwalker"]
    assert plan.hypothesis == "Aldrin was second." and not plan.empty
    assert parse_plan("no json here").empty
    assert parse_plan('{"titles": ["Apollo 11", "Switzerland"]}', already_tried=["apollo 11"]).titles == ["Switzerland"]
    plan = parse_plan('{"titles": ["A", "B", "C", "D", "E"], "queries": [], "subquestion": " Who is  X? "}')
    assert plan.titles == ["A", "B", "C", "D"] and plan.subquestion == "Who is X?"


def test_query_planner_shows_found_passages_in_follow_up():
    prompts = []

    def fake_generate(prompt, max_new_tokens):
        prompts.append(prompt)
        return '{"titles": ["Switzerland"], "queries": ["Swiss capital"], "hypothesis": "Bern is the capital."}'

    planner = QueryPlanner(fake_generate)
    assert planner.plan("Q?").titles == ["Switzerland"]
    found = [Passage("Eurovision Song Contest 2025", "", "u", "It was held in Basel, Switzerland. " * 40)]
    plan = planner.follow_up("Q?", found, tried=["Eurovision Song Contest 2025"])
    assert plan.queries == ["Swiss capital"]
    assert "Basel, Switzerland" in prompts[1] and "Eurovision Song Contest 2025" in prompts[1]
    assert len(prompts[1]) < 1500  # passages are truncated


# ---- Grounding -----------------------------------------------------------------------------------------------
def test_sentences_citations_and_not_found():
    text = "Edwin E. Aldrin Jr. was second [1]. He served in the U.S. Air Force [2]. He was born in 1930."
    assert split_sentences(text) == [
        "Edwin E. Aldrin Jr. was second [1].",
        "He served in the U.S. Air Force [2].",
        "He was born in 1930.",
    ]
    assert limit_sentences(text, 2) == "Edwin E. Aldrin Jr. was second [1]. He served in the U.S. Air Force [2]."
    assert normalize_citations("Bern [1, 3] [2;4].") == "Bern [1][3] [2][4]."
    assert cited_numbers("A [2][1] B [2]") == [2, 1]
    assert drop_invalid_citations("A [1][9] B [0]", passage_count=2) == "A [1] B "
    assert strip_citations("Bern [1][2] is the capital [3].") == "Bern is the capital."
    assert is_not_found(NOT_FOUND) and is_not_found("**NOT FOUND**")
    assert is_not_found("The passages do not state who won.")
    assert is_not_found("Based on the passages: NOT FOUND.")
    assert split_evidence("Evidence: X won [2]; X was born in Y [1].\nAnswer: Y [1][2].") == (
        "X won [2]; X was born in Y [1].",
        "Y [1][2].",
    )
    assert split_evidence("**Evidence:** none\n**Answer:** NOT FOUND") == ("none", NOT_FOUND)
    assert split_evidence("Bern [1].") == ("", "Bern [1].")  # no marker: all answer
    assert not is_not_found("The wreck was not found until 1985 [1].")
    assert not is_not_found("Bern is the capital [1]; the passages do not mention its size.")  # cited: an answer


@pytest.fixture()
def tiny_model_and_tokenizer(tokenizer_dir):
    tokenizer = load_tokenizer(tokenizer_dir)
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=len(tokenizer),
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_dim=128,
        max_seq_len=512,
        gradient_checkpointing=False,
    )
    return Transformer(config).eval(), tokenizer


def test_support_probability_is_a_probability(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    passages = format_passages([Passage("Bern", "", "u", "Bern is the de facto capital of Switzerland.")])
    support = support_probability(model, tokenizer, torch.device("cpu"), "Capital?", "Bern [1].", passages)
    assert 0.0 <= support <= 1.0


# ---- The whole pipeline, multi-hop ---------------------------------------------------------------------------
EUROVISION = WikiPage(
    "Eurovision Song Contest 2025",
    "https://en.wikipedia.org/wiki/Eurovision_Song_Contest_2025",
    "The Eurovision Song Contest 2025 was held at St. Jakobshalle in Basel, Switzerland. Austria won the contest.",
)
SWITZERLAND = WikiPage(
    "Switzerland",
    "https://en.wikipedia.org/wiki/Switzerland",
    "Switzerland is a landlocked country in Europe. Bern is its federal city and de facto capital.",
)


class ScriptedModel:
    """Stands in for the generator: answers each kind of prompt from a script and records the calls."""

    def __init__(self, answers: list[str]):
        self.answers, self.prompts = list(answers), []

    def __call__(self, prompt: str, max_new_tokens: int) -> str:
        self.prompts.append(prompt)
        if prompt.startswith(PLAN_PROMPT.split("\n")[0]) and "Already looked up" not in prompt:
            return '{"titles": ["Eurovision Song Contest 2025"], "queries": [], "hypothesis": "held in Basel"}'
        if "Already looked up" in prompt:
            return (
                '{"titles": ["Switzerland"], "queries": ["Swiss federal city"], "hypothesis": "Bern", '
                '"subquestion": "What is the capital of Switzerland?"}'
            )
        return self.answers.pop(0)


@pytest.fixture()
def multi_hop_pipeline(tmp_path, tiny_model_and_tokenizer, monkeypatch):
    model, tokenizer = tiny_model_and_tokenizer
    writer = WikiSource(tmp_path / "cache")
    for page in (EUROVISION, SWITZERLAND):
        writer.save_page(page)

    def build(answers: list[str], **options) -> tuple[WikiRAG, ScriptedModel]:
        pipeline = WikiRAG(
            model,
            tokenizer,
            torch.device("cpu"),
            WikiSource(tmp_path / "cache", offline=True),
            chat=True,
            top_k=3,
            pages=1,
            token_budget=512,
            max_new_tokens=32,
            passage_tokens=60,
            overlap_tokens=8,
            **options,
        )
        scripted = ScriptedModel(answers)
        monkeypatch.setattr(pipeline, "_generate", scripted)
        if pipeline.planner is not None:
            pipeline.planner.generate = scripted
        return pipeline, scripted

    monkeypatch.setattr(Answer, "support_probability", lambda *args: 0.93)
    return build


QUESTION = "What is the capital of the country that hosted the Eurovision Song Contest 2025?"


def test_multi_hop_question_takes_a_second_round(multi_hop_pipeline):
    pipeline, scripted = multi_hop_pipeline(
        [
            f"Evidence: the contest was held in Basel, Switzerland [1].\nAnswer: {NOT_FOUND}",
            "Evidence: Bern is the federal city [1].\nAnswer: Bern is the capital of Switzerland [1]. "
            "It hosts the government. It is old.",
        ]
    )
    result = pipeline.answer(QUESTION)
    assert [trace.new_pages for trace in result.rounds] == [["Eurovision Song Contest 2025"], ["Switzerland"]]
    assert result.rounds[0].answer == NOT_FOUND
    assert result.rounds[0].evidence == "the contest was held in Basel, Switzerland [1]."
    assert result.answer == "Bern is the capital of Switzerland [1]. It hosts the government."  # 2 sentences
    assert result.source == SOURCE_WIKIPEDIA and result.support == 0.93 and result.verified
    assert result.citations == [1] and result.cited_passages[0].title == "Switzerland"
    assert "Basel, Switzerland" in scripted.prompts[2]  # the follow-up plan saw what round 1 found
    assert result.rounds[1].plan.subquestion == "What is the capital of Switzerland?"
    assert {"plan", "fetch", "rank", "generate", "verify", "total"} <= set(result.timings)
    assert "verified (support 0.93)" in source_line(result)
    json.dumps(result_to_json(result))  # serialisable for --json


def test_clearly_unsupported_answer_is_labelled_as_model_knowledge(multi_hop_pipeline, monkeypatch):
    pipeline, _ = multi_hop_pipeline(["Bern [1].", "Bern [1].", "Bern."])
    monkeypatch.setattr(Answer, "support_probability", lambda *args: 0.01)
    result = pipeline.answer(QUESTION)
    assert [trace.support for trace in result.rounds] == [0.01, 0.01]  # retried, then demoted
    assert result.source == SOURCE_MODEL and result.answer == f"{FALLBACK_PREFIX} Bern."
    assert result.support is None and not result.verified

    # The follow-up planner sees each fetched article's lead, where bridge entities are named.
    pages = {page.url: page for page in (EUROVISION, SWITZERLAND)}
    leads = pipeline._follow_up_evidence([], pages)
    assert [passage.title for passage in leads] == ["Eurovision Song Contest 2025", "Switzerland"]
    assert all(passage.section == "" for passage in leads)


def test_follow_up_round_reserves_prompt_slots_for_its_new_pages(multi_hop_pipeline):
    pipeline, _ = multi_hop_pipeline([])
    first_hop = [
        RankedPassage(Passage(EUROVISION.title, f"Section {n}", EUROVISION.url, f"Contest fact {n}."), 1.0)
        for n in range(pipeline.top_k)
    ]
    result = pipeline._reserve_new_evidence(QUESTION, first_hop, [SWITZERLAND], SearchPlan(), [])
    new = [item for item in result if item.passage.url == SWITZERLAND.url]
    assert len(result) == pipeline.top_k and 1 <= len(new) <= 2
    assert result[0] == first_hop[0] and result[-len(new) :] == new  # the weakest old slots make room
    # Quota met (or no other new passage left): nothing changes.
    already_there = [*first_hop[: pipeline.top_k - len(new)], *new]
    assert pipeline._reserve_new_evidence(QUESTION, already_there, [SWITZERLAND], SearchPlan(), []) == already_there


def test_fallback_answers_from_model_knowledge_and_can_be_disabled(multi_hop_pipeline):
    pipeline, _ = multi_hop_pipeline([NOT_FOUND, NOT_FOUND, "Bern."])
    result = pipeline.answer(QUESTION)
    assert result.source == SOURCE_MODEL and result.answer == f"{FALLBACK_PREFIX} Bern."
    assert len(result.rounds) == 2 and not result.verified

    pipeline, _ = multi_hop_pipeline([NOT_FOUND], fallback=False, rounds=1)
    result = pipeline.answer(QUESTION)
    assert result.source == SOURCE_NONE and result.answer == NOT_FOUND and len(result.rounds) == 1


def test_classic_mode_has_no_planner_or_verifier(multi_hop_pipeline):
    pipeline, scripted = multi_hop_pipeline(["Basel [1].", "Bern."], use_planner=False, verify=False)
    result = pipeline.answer(QUESTION)
    assert len(result.rounds) == 1 and result.support is None and result.answer == "Basel [1]."
    assert len(scripted.prompts) == 1  # no planning prompt
    closed_book = pipeline.answer(QUESTION, use_retrieval=False)
    assert closed_book.source == SOURCE_MODEL and closed_book.passages == []


def test_chat_prompt_asks_for_citations_and_keeps_table_rows():
    passages = [Passage("Moon", "Walkers", "u", "No.: 1; Name: Neil Armstrong\nNo.: 2; Name: Buzz Aldrin")]
    prompt = build_prompt("Who was second?", passages, chat=True)
    assert "[1] Moon - Walkers\nNo.: 1; Name: Neil Armstrong\nNo.: 2; Name: Buzz Aldrin" in prompt
    assert NOT_FOUND in prompt and "at most two sentences" in prompt and "cite" in prompt
    assert "Evidence:" in prompt and "Answer:" in prompt
    assert build_prompt("Who was second?", [], chat=True).startswith("Answer the question in at most two sentences")
    assert "one sentence" in build_prompt("Q?", passages, chat=True, max_sentences=1)


def test_cli_defaults_to_the_advanced_pipeline():
    parser = argparse.ArgumentParser()
    add_pipeline_arguments(parser)
    args = parser.parse_args([])
    assert args.retriever == "hybrid" and not args.no_rerank and not args.no_planner and not args.no_verify
    assert args.rounds == 2 and args.top_k == 5 and args.token_budget == 2048 and args.repetition_penalty is None
    classic = parser.parse_args(["--retriever", "bm25", "--no-planner", "--no-verify", "--rounds", "1"])
    assert classic.retriever == "bm25" and classic.no_planner and classic.no_verify and classic.rounds == 1
