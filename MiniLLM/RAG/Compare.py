"""Measure what retrieval adds: answer a question set with and without Wikipedia passages.

    python -m MiniLLM.RAG.Compare                                    # EvalPrompts/RagHardQuestions.jsonl
    python -m MiniLLM.RAG.Compare --questions EvalPrompts/RagQuestions.jsonl --out results/rag_easy.md
    python -m MiniLLM.RAG.Compare --retriever bm25 --no-planner --no-verify --rounds 1   # ablation: classic RAG
    python -m MiniLLM.RAG.Compare --offline                          # rerun on the cached pages only

The default set is built so retrieval has to matter: table lookups, events after the model's training cutoff,
multi-hop questions, one unanswerable question and one control. (The older RagQuestions.jsonl holds famous facts
that Qwen3-4B answers 15/15 without retrieval, so it cannot show what retrieval adds.)

Scoring. An answer is correct when it contains one of the accepted answers as whole words (case-insensitive),
citation markers removed. "Retrieval hit": the prompt passages contained an accepted answer, which separates
retrieval failures (the passages missed it) from generation failures (the model ignored or garbled them).
"Citation hit": a passage the answer cites contains an accepted answer. "Verified": the verifier judged the
prompt passages to state the answer (support >= 0.5).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from MiniLLM.RAG.Answer import SOURCE_WIKIPEDIA, add_pipeline_arguments, describe_pipeline, load_pipeline
from MiniLLM.RAG.Grounding import strip_citations

DEFAULT_QUESTIONS = "EvalPrompts/RagHardQuestions.jsonl"
DEFAULT_REPORT = "results/rag_comparison.md"


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def contains_answer(text: str, accepted_answers: list[str]) -> bool:
    normalized = f" {normalize(strip_citations(text))} "
    return any(f" {normalize(answer)} " in normalized for answer in accepted_answers)


def load_questions(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as question_file:
        return [json.loads(line) for line in question_file if line.strip()]


def mark(correct: bool | None) -> str:
    return "-" if correct is None else "ok" if correct else "x"


def markdown_cell(text: str, limit: int = 90) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def rate(rows: list[dict], key: str) -> str:
    """hits/total over the rows where the metric applies (value not None)."""
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return "-"
    hits = sum(bool(value) for value in values)
    return f"{hits}/{len(values)} ({100 * hits / len(values):.0f}%)"


def build_report(rows: list[dict], model_description: str) -> str:
    seconds = [row["seconds"] for row in rows if row.get("seconds") is not None]
    lines = [
        "# RAG comparison: answers with and without Wikipedia retrieval",
        "",
        f"Pipeline: {model_description}",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Correct without retrieval | {rate(rows, 'correct_without')} |",
        f"| Correct with retrieval | {rate(rows, 'correct_with')} |",
        f"| Retrieval hit (answer in the prompt passages) | {rate(rows, 'retrieval_hit')} |",
        f"| Answered from Wikipedia (not the fallback) | {rate(rows, 'from_wikipedia')} |",
        f"| Citation hit (a cited passage holds the answer) | {rate(rows, 'citation_hit')} |",
        f"| Verified by the grounding check | {rate(rows, 'verified')} |",
    ]
    if seconds:
        lines.append(f"| Mean seconds per question (with retrieval) | {sum(seconds) / len(seconds):.1f} |")

    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_type[row.get("type") or "all"].append(row)
    if len(by_type) > 1:
        lines += [
            "",
            "| Type | Questions | Without | With | Hit |",
            "|---|---|---|---|---|",
        ]
        for question_type, type_rows in by_type.items():
            lines.append(
                f"| {question_type} | {len(type_rows)} | {rate(type_rows, 'correct_without')} "
                f"| {rate(type_rows, 'correct_with')} | {rate(type_rows, 'retrieval_hit')} |"
            )

    lines += [
        "",
        "| Question | Expected | Hit | Without retrieval | With retrieval | Support |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        support = row.get("support")
        lines.append(
            f"| {markdown_cell(row['question'], 60)} | {markdown_cell(row['answers'][0], 20)} "
            f"| {mark(row['retrieval_hit'])} "
            f"| {mark(row['correct_without'])} {markdown_cell(row['answer_without'])} "
            f"| {mark(row['correct_with'])} {markdown_cell(row['answer_with'])} "
            f"| {'-' if support is None else f'{support:.2f}'} |"
        )
    return "\n".join(lines) + "\n"


def score_row(item: dict, with_retrieval, without_retrieval) -> dict:
    answers = item["answers"]
    cited = with_retrieval.cited_passages
    return {
        "question": item["question"],
        "type": item.get("type"),
        "answers": answers,
        "answer_with": with_retrieval.answer,
        "answer_without": without_retrieval.answer if without_retrieval else "",
        "correct_with": contains_answer(with_retrieval.answer, answers),
        "correct_without": contains_answer(without_retrieval.answer, answers) if without_retrieval else None,
        "retrieval_hit": contains_answer(" ".join(passage.text for passage in with_retrieval.passages), answers),
        "from_wikipedia": with_retrieval.source == SOURCE_WIKIPEDIA,
        "citation_hit": contains_answer(" ".join(passage.text for passage in cited), answers) if cited else None,
        "verified": with_retrieval.verified if with_retrieval.support is not None else None,
        "support": with_retrieval.support,
        "rounds": len(with_retrieval.rounds),
        "seconds": round(with_retrieval.timings.get("total", 0.0), 2),
        "sources": [passage.label for passage in with_retrieval.passages],
        "plans": [
            {
                "titles": trace.plan.titles,
                "queries": trace.plan.queries,
                "subquestion": trace.plan.subquestion,
                "pages": trace.new_pages,
                "top_passages": [item.passage.label for item in trace.ranked],
                "evidence": trace.evidence,
                "answer": trace.answer,
                "support": trace.support,
            }
            for trace in with_retrieval.rounds
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", default=DEFAULT_QUESTIONS)
    parser.add_argument("--out", default=DEFAULT_REPORT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-without", action="store_true", help="do not answer without retrieval")
    add_pipeline_arguments(parser)
    args = parser.parse_args()

    questions = load_questions(args.questions)[: args.limit]
    pipeline = load_pipeline(args)
    started = time.perf_counter()
    rows = []
    for number, item in enumerate(questions, start=1):
        with_retrieval = pipeline.answer(item["question"])
        without_retrieval = None if args.skip_without else pipeline.answer(item["question"], use_retrieval=False)
        row = score_row(item, with_retrieval, without_retrieval)
        rows.append(row)
        print(
            f"[{number}/{len(questions)}] hit={row['retrieval_hit']!s:5} without={row['correct_without']!s:5} "
            f"with={row['correct_with']!s:5} rounds={row['rounds']} {row['seconds']:5.1f}s {item['question']}",
            flush=True,
        )

    report = build_report(rows, describe_pipeline(pipeline, args))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report, encoding="utf-8")
    Path(args.out).with_suffix(".jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    print(report)
    print(f"Wrote {args.out} in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
