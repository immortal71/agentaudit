"""Substring and n-gram contamination scanning of benchmark tasks against a
corpus (see :mod:`agentaudit.contamination.corpus` for what "corpus" means
here and its limits).

Two independent signals, because they catch different things:

- **n-gram overlap**: what fraction of a task's word n-grams (default n=13,
  the window size used in GPT-3/PaLM-style dedup) appear verbatim anywhere in
  the corpus. Robust to the task being *embedded* in a larger document (a
  blog post that discusses the problem, a repo containing the solution file
  among other files) but doesn't by itself prove the task text was copied
  wholesale.
- **substring match**: whether long, contiguous spans of the task's raw text
  appear verbatim in some corpus document. A much stronger, more literal
  contamination signal, but brittle to any paraphrase or reformatting.

A task tripping both is the strongest available finding shy of literally
finding the benchmark's release commit in the corpus.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

_WORD_RE = re.compile(r"\S+")


def tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text)


def build_ngrams(text: str, n: int = 13) -> set:
    tokens = tokenize(text)
    if len(tokens) < n:
        return set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def sliding_windows(text: str, window_chars: int = 60, stride: int = 30) -> List[str]:
    if len(text) <= window_chars:
        return [text] if text.strip() else []
    return [text[i : i + window_chars] for i in range(0, len(text) - window_chars + 1, stride)]


@dataclass
class TaskContaminationResult:
    task_id: str
    n_ngrams: int
    n_ngrams_matched: int
    ngram_overlap_ratio: float
    substring_hits: List[Dict[str, str]]  # [{"window": ..., "doc_id": ...}]
    flagged: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "n_ngrams": self.n_ngrams,
            "n_ngrams_matched": self.n_ngrams_matched,
            "ngram_overlap_ratio": self.ngram_overlap_ratio,
            "n_substring_hits": len(self.substring_hits),
            "substring_hits": self.substring_hits,
            "flagged": self.flagged,
        }


@dataclass
class ContaminationReport:
    corpus_description: str
    n: int
    ngram_flag_threshold: float
    results: List[TaskContaminationResult]

    @property
    def n_flagged(self) -> int:
        return sum(1 for r in self.results if r.flagged)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "corpus_description": self.corpus_description,
            "n_gram_size": self.n,
            "ngram_flag_threshold": self.ngram_flag_threshold,
            "n_tasks": len(self.results),
            "n_flagged": self.n_flagged,
            "results": [r.to_dict() for r in self.results],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        d = self.to_dict()
        lines = [
            "# Contamination scan report",
            "",
            f"- corpus: {d['corpus_description']}",
            f"- n-gram size: {d['n_gram_size']}",
            f"- flag threshold: >= {d['ngram_flag_threshold']:.0%} of a task's n-grams found in corpus",
            f"- tasks scanned: {d['n_tasks']}",
            f"- tasks flagged: {d['n_flagged']}",
            "",
        ]
        if d["n_flagged"]:
            lines.append("| task | n-gram overlap | substring hits |")
            lines.append("|---|---|---|")
            for r in d["results"]:
                if r["flagged"]:
                    lines.append(
                        f"| {r['task_id']} | {r['ngram_overlap_ratio']:.1%} "
                        f"({r['n_ngrams_matched']}/{r['n_ngrams']}) | {r['n_substring_hits']} |"
                    )
            lines.append("")
        return "\n".join(lines)


class ContaminationScanner:
    def __init__(self, corpus, n: int = 13, ngram_flag_threshold: float = 0.5, window_chars: int = 60):
        self.corpus = corpus
        self.n = n
        self.ngram_flag_threshold = ngram_flag_threshold
        self.window_chars = window_chars

    def scan_task(self, task_id: str, text: str) -> TaskContaminationResult:
        task_ngrams = build_ngrams(text, self.n)
        corpus_ngrams = self.corpus.ngrams()
        matched = task_ngrams & corpus_ngrams
        ratio = (len(matched) / len(task_ngrams)) if task_ngrams else 0.0

        substring_hits = []
        for window in sliding_windows(text, self.window_chars, self.window_chars // 2):
            for doc_id in self.corpus.contains_substring(window):
                substring_hits.append({"window": window, "doc_id": doc_id})

        flagged = ratio >= self.ngram_flag_threshold or bool(substring_hits)

        return TaskContaminationResult(
            task_id=task_id,
            n_ngrams=len(task_ngrams),
            n_ngrams_matched=len(matched),
            ngram_overlap_ratio=ratio,
            substring_hits=substring_hits,
            flagged=flagged,
        )

    def scan_tasks(self, tasks: Sequence[Dict[str, str]], corpus_description: str = "") -> ContaminationReport:
        """`tasks`: [{"id": ..., "text": ...}, ...]"""
        results = [self.scan_task(t["id"], t["text"]) for t in tasks]
        return ContaminationReport(
            corpus_description=str(corpus_description or getattr(self.corpus, "root", "corpus")),
            n=self.n,
            ngram_flag_threshold=self.ngram_flag_threshold,
            results=results,
        )
