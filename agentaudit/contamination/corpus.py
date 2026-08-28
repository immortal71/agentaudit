"""Corpus backends for the contamination scanner.

agentaudit doesn't ship a copy of anyone's training corpus (there isn't one
universal "public training corpora" blob to ship, and most of them are
terabytes). Instead it defines a small :class:`CorpusIndex` protocol and lets
you point the scanner at whatever corpus access you actually have:

- :class:`LocalDirectoryCorpus` -- a local directory of text/code (a corpus
  sample you've downloaded, a cloned repo, a dataset export). This is the
  practical case for most audits: you're checking a benchmark against a
  specific suspected source, not re-deriving an index of the entire internet.
- :class:`InMemoryCorpus` -- a small list of (doc_id, text) pairs, mainly for
  tests and for corpora small enough to hold in memory directly.

Both are exact, in-memory implementations, honestly documented as suited to
corpora that fit in memory (up to maybe a few GB of text) -- not a substitute
for a real internet-scale n-gram index (Google's infini-gram, the RedPajama /
Dolma dedup tooling, etc). If you have access to one of those, implement
:class:`CorpusIndex` against its API and every scanner function here keeps
working unchanged.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List, Protocol, Set, Tuple


TEXT_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".c", ".cpp", ".h", ".hpp",
    ".rb", ".php", ".cs", ".swift", ".kt", ".scala", ".sh", ".md", ".txt", ".rst", ".json",
    ".yaml", ".yml", ".html", ".css", ".sql", ".ipynb",
}


class CorpusIndex(Protocol):
    """Minimal interface the scanner needs. Implement this against your own
    corpus access (a search API, a local index, whatever) to plug it in."""

    def doc_ids(self) -> Iterable[str]: ...

    def ngrams(self) -> Set[str]:
        """All n-grams (for whatever n the corpus was built with) present anywhere in the corpus."""
        ...

    def contains_substring(self, candidate: str) -> List[str]:
        """Doc ids of every document containing `candidate` verbatim."""
        ...


class InMemoryCorpus:
    def __init__(self, docs: List[Tuple[str, str]], n: int = 13):
        self.n = n
        self._docs: Dict[str, str] = dict(docs)
        self._ngrams: Set[str] = set()
        for text in self._docs.values():
            self._ngrams |= _build_ngrams(text, n)

    def doc_ids(self) -> Iterable[str]:
        return self._docs.keys()

    def ngrams(self) -> Set[str]:
        return self._ngrams

    def contains_substring(self, candidate: str) -> List[str]:
        return [doc_id for doc_id, text in self._docs.items() if candidate in text]


class LocalDirectoryCorpus:
    """Indexes every text-ish file under `root` as one document, keyed by its
    path relative to `root`. Suited to a local corpus sample -- a cloned repo,
    a dataset export, a directory of scraped pages -- not to something you'd
    want to re-download every run: build once, reuse the object.
    """

    def __init__(self, root: str, n: int = 13, extensions: Set[str] = None, max_file_bytes: int = 5_000_000):
        self.root = Path(root)
        self.n = n
        extensions = extensions or TEXT_EXTENSIONS
        self._docs: Dict[str, str] = {}
        self._ngrams: Set[str] = set()

        for dirpath, _dirnames, filenames in os.walk(self.root):
            for fname in filenames:
                if Path(fname).suffix.lower() not in extensions:
                    continue
                fpath = Path(dirpath) / fname
                try:
                    if fpath.stat().st_size > max_file_bytes:
                        continue
                    text = fpath.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                doc_id = str(fpath.relative_to(self.root))
                self._docs[doc_id] = text
                self._ngrams |= _build_ngrams(text, n)

    def doc_ids(self) -> Iterable[str]:
        return self._docs.keys()

    def ngrams(self) -> Set[str]:
        return self._ngrams

    def contains_substring(self, candidate: str) -> List[str]:
        return [doc_id for doc_id, text in self._docs.items() if candidate in text]


def _build_ngrams(text: str, n: int) -> Set[str]:
    from .scanner import build_ngrams

    return build_ngrams(text, n)
