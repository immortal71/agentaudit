import pytest

from agentaudit.contamination import ContaminationScanner, InMemoryCorpus, LocalDirectoryCorpus, build_ngrams


def test_build_ngrams_basic():
    text = "the quick brown fox jumps over the lazy dog"
    grams = build_ngrams(text, n=3)
    assert "the quick brown" in grams
    assert "fox jumps over" in grams
    assert len(grams) == 7  # 9 tokens, n=3 -> 7 windows


def test_scanner_flags_a_task_copied_verbatim_into_the_corpus():
    task_text = (
        "Given an integer array nums, return the number of contiguous subarrays "
        "that have a sum equal to k using a running prefix sum and a hashmap."
    )
    corpus = InMemoryCorpus(
        docs=[("leetcode_solutions.md", f"## Problem 560\n\n{task_text}\n\nSolution: use prefix sums.")],
        n=5,
    )
    scanner = ContaminationScanner(corpus, n=5, ngram_flag_threshold=0.5)
    result = scanner.scan_task("task-1", task_text)

    assert result.flagged
    assert result.ngram_overlap_ratio == pytest.approx(1.0)
    assert len(result.substring_hits) > 0


def test_scanner_does_not_flag_an_unrelated_task():
    corpus = InMemoryCorpus(
        docs=[("unrelated.md", "This document is about gardening tips and has nothing to do with code.")],
        n=5,
    )
    scanner = ContaminationScanner(corpus, n=5, ngram_flag_threshold=0.5)
    result = scanner.scan_task("task-2", "Write a function that reverses a linked list in place.")

    assert not result.flagged
    assert result.ngram_overlap_ratio == 0.0
    assert result.substring_hits == []


def test_scanner_partial_overlap_below_threshold_not_flagged():
    # Corpus contains only the first half of the task text verbatim.
    task_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    corpus = InMemoryCorpus(docs=[("partial.md", "alpha beta gamma delta epsilon zeta -- unrelated tail content here")], n=3)
    scanner = ContaminationScanner(corpus, n=3, ngram_flag_threshold=0.9)
    result = scanner.scan_task("task-3", task_text)
    assert 0.0 < result.ngram_overlap_ratio < 0.9
    assert not result.flagged


def test_local_directory_corpus_indexes_text_files(tmp_path):
    (tmp_path / "solution.py").write_text(
        "def two_sum(nums, target):\n    seen = {}\n    for i, n in enumerate(nums):\n"
        "        if target - n in seen:\n            return [seen[target - n], i]\n        seen[n] = i\n"
    )
    (tmp_path / "ignored.bin").write_bytes(b"\x00\x01\x02")

    corpus = LocalDirectoryCorpus(str(tmp_path), n=4)
    assert "solution.py" in list(corpus.doc_ids())
    assert "ignored.bin" not in list(corpus.doc_ids())
    assert len(corpus.ngrams()) > 0

    hits = corpus.contains_substring("seen[n] = i")
    assert hits == ["solution.py"]
