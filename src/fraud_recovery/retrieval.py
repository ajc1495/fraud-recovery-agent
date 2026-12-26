"""Search over the banks' policies: by keywords and by meaning, and the two merged.

- **Keywords (BM25).** A passage scores for each word of the question it contains, more for a
  rare word ("shadow") than a common one ("bank"), more if the word is repeated, and less if
  the passage is long (it has more chances to contain anything). Written here by hand, so every
  part can be explained. Good at exact terms: "shadow reversal", "Annexure 1", "90 days".
- **Meaning (embeddings).** A small model turns each passage, and the question, into a list of
  384 numbers, so that texts that mean the same land close together; the score is the cosine
  of the angle between two of them. Finds "I told the bank late" for "delay in reporting",
  which share no word. Runs on the laptop (fastembed, ONNX), so it costs nothing and no text
  leaves the machine.
- **Both (reciprocal rank fusion).** Each passage gets 1 / (60 + its rank) from each list, and
  the sums decide. Ranks, not scores, because the two scores are on different scales; 60 is the
  constant from the paper that introduced it (Cormack et al., 2009), and it keeps one list's
  first place from outweighing a passage that both lists rank well.

Which works best is measured, not assumed: evals/retrieval.py asks questions whose answers we
know and counts how often each one finds them. On the nine policies (2026-12-26), the right
passage was among the first five for 98% of the questions with both, 84% with either alone.
"""

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from py_rust_stemmers import SnowballStemmer

from fraud_recovery import bank_policies
from fraud_recovery.bank_policies import Chunk, load_policy_book

Mode = Literal["keywords", "meaning", "both"]
RRF_K = 60
RESULTS = 5  # passages per search: the right one was 4th or 5th for 1 question in 5

POLICY_DATA = Path("data/local/policies")  # raw/: the PDFs; index/: the search index
MODEL_CACHE = Path("data/local/models")

_WORD = re.compile(r"[a-z0-9]+")
# "authorised" and "authorized" must be one word: banks spell it both ways.
_BRITISH = re.compile(r"(?<=[a-z]{3})is(e|ed|es|ing|ation|ations)\b")
STOPWORDS = frozenset(
    "a an and any are as at be been by can could do does for from had has have how i if in into "
    "is it its me my no not of on or our shall should so such than that the their them then "
    "there these they this to was we were what when where which who will with would you "
    "your".split()
)


_STEM = SnowballStemmer("english").stem_word


def tokens(text: str) -> list[str]:
    """The words BM25 compares: lowercase, without stopwords, cut to their stem ("reported",
    "reporting" -> "report")."""
    words = _WORD.findall(_BRITISH.sub(r"iz\1", text.lower()))
    return [_STEM(word) for word in words if word not in STOPWORDS]


class BM25:
    """Okapi BM25 over lists of words. k1: how fast repeating a word stops adding to the score;
    b: how much a long passage is held back (0: not at all, 1: in full)."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.lengths = [len(words) for words in documents]
        self.average = sum(self.lengths) / len(documents) if documents else 0.0
        # The postings: for each word, the passages it is in and how often.
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, words in enumerate(documents):
            for word, count in Counter(words).items():
                self.postings[word].append((i, count))
        n = len(documents)
        self.idf = {
            word: math.log(1 + (n - len(found) + 0.5) / (len(found) + 0.5))
            for word, found in self.postings.items()
        }

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.lengths))
        for word in set(query):
            for i, count in self.postings.get(word, ()):
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
                out[i] += self.idf[word] * count * (self.k1 + 1) / (count + norm)
        return out


class Embedder(Protocol):
    """Turns texts into unit-length vectors; the same model for passages and questions."""

    name: str

    def documents(self, texts: list[str]) -> np.ndarray: ...

    def query(self, text: str) -> np.ndarray: ...


def unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return (vectors / np.where(norms == 0, 1, norms)).astype(np.float32)


class FastEmbedder:
    """BAAI's bge-small-en-v1.5 through fastembed: a 66 MB quantised ONNX file, downloaded once
    into `cache_dir`, run on the CPU."""

    name = "BAAI/bge-small-en-v1.5"
    # The instruction its authors recommend for a short question against longer passages.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, cache_dir: Path, query_prefix: bool = True, offline: bool = False) -> None:
        from fastembed import TextEmbedding  # slow to import: only when search is used

        # offline: use the files in cache_dir, never download (fastembed raises ValueError).
        self._model = TextEmbedding(self.name, cache_dir=str(cache_dir), local_files_only=offline)
        self._prefix = self.QUERY_PREFIX if query_prefix else ""

    def documents(self, texts: list[str]) -> np.ndarray:
        return unit(np.array(list(self._model.passage_embed(texts))))

    def query(self, text: str) -> np.ndarray:
        return unit(np.array(next(iter(self._model.query_embed(self._prefix + text)))))


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def searchable(chunk: Chunk) -> str:
    """What is searched: the passage with the heading it falls under ("6.4 Limited liability")."""
    return f"{chunk.section}\n{chunk.text}" if chunk.section else chunk.text


def fuse(rankings: Iterable[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal rank fusion: each list gives 1 / (k + rank), rank counted from 1."""
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] += 1 / (k + rank)
    return dict(fused)


@dataclass
class PolicyIndex:
    chunks: list[Chunk]
    vectors: np.ndarray  # one unit vector per chunk
    embedder: Embedder
    _bm25: BM25 = field(init=False, repr=False)
    _by_policy: dict[str, list[int]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.vectors) != len(self.chunks):
            raise ValueError("one vector per chunk")
        self._bm25 = BM25([tokens(searchable(chunk)) for chunk in self.chunks])
        self._by_policy = defaultdict(list)
        for i, chunk in enumerate(self.chunks):
            self._by_policy[chunk.policy].append(i)

    @property
    def policies(self) -> set[str]:
        return set(self._by_policy)

    def search(
        self, policy: str, question: str, k: int = RESULTS, mode: Mode = "both"
    ) -> list[Hit]:
        """The k passages of one bank's policy that best answer the question."""
        mine = self._by_policy.get(policy, [])
        if not mine:
            return []
        ranked: list[list[int]] = []
        scores: dict[int, float] = {}
        if mode in ("keywords", "both"):
            bm25 = self._bm25.scores(tokens(question))
            # Only passages with a word of the question are ranked by keywords.
            ranked.append(sorted((i for i in mine if bm25[i] > 0), key=lambda i: (-bm25[i], i)))
            scores = {i: float(bm25[i]) for i in ranked[-1]}
        if mode in ("meaning", "both"):
            cosine = self.vectors[mine] @ self.embedder.query(question)
            order = sorted(range(len(mine)), key=lambda j: (-cosine[j], mine[j]))
            ranked.append([mine[j] for j in order])
            scores = {mine[j]: float(cosine[j]) for j in order}
        if mode == "both":
            scores = fuse(ranked)
            best = sorted(scores, key=lambda i: (-scores[i], i))
        else:
            best = ranked[0]
        return [Hit(self.chunks[i], scores[i]) for i in best[:k]]

    # -------------------------------------------------------------- saved on disk

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        meta = {
            **recipe(self.embedder.name, self.policies),
            "chunks": [asdict(chunk) for chunk in self.chunks],
        }
        (folder / "chunks.json").write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
        np.save(folder / "vectors.npy", self.vectors)


def recipe(model: str, policies: Iterable[str]) -> dict:
    """Everything the passages and vectors depend on. A saved index whose recipe differs from
    today's was made from other files, pages or settings, and must be built again."""
    book = load_policy_book()
    return {
        "model": model,
        "chunking": {
            "max_words": bank_policies.MAX_WORDS,
            "min_words": bank_policies.MIN_WORDS,
            "overlap_words": bank_policies.OVERLAP_WORDS,
        },
        "policies": {
            pid: {"sha256": book.policies[pid].sha256, "pages": book.policies[pid].pages}
            for pid in sorted(policies)
            if pid in book.policies
        },
    }


class SearchUnavailable(Exception):
    """The policy search isn't set up on this computer. The message says how to set it up."""


class IndexOutOfDate(SearchUnavailable):
    """The saved index was built from other files, pages, settings or model: build it again."""


def build_index(chunks: list[Chunk], embedder: Embedder) -> PolicyIndex:
    vectors = embedder.documents([searchable(chunk) for chunk in chunks]) if chunks else None
    return PolicyIndex(chunks, vectors if vectors is not None else np.zeros((0, 1)), embedder)


def load_index(folder: Path, embedder: Embedder) -> PolicyIndex:
    meta = json.loads((folder / "chunks.json").read_text("utf-8"))
    if meta.get("model") != embedder.name:
        raise IndexOutOfDate(f"built with {meta.get('model')}, not {embedder.name}")
    # Through JSON and back, so a tuple of pages compares equal to the list it was saved as.
    today = json.loads(json.dumps(recipe(embedder.name, meta.get("policies", {}))))
    if meta.get("chunking") != today["chunking"]:
        raise IndexOutOfDate("built with other passage sizes")
    for pid, then in meta["policies"].items():
        if today["policies"].get(pid) != then:
            raise IndexOutOfDate(f"the policy {pid} or its pages changed since the index was built")
    chunks = [Chunk(**raw) for raw in meta["chunks"]]
    return PolicyIndex(chunks, np.load(folder / "vectors.npy"), embedder)


@cache
def default_index() -> PolicyIndex:
    """The index that `python -m fraud_recovery policies build` saved, loaded once. Offline: the
    app never downloads a model in the middle of a chat (the build downloads it)."""
    folder = POLICY_DATA / "index"
    if not (folder / "chunks.json").exists():
        raise SearchUnavailable("no index: run python -m fraud_recovery policies build")
    try:
        embedder = FastEmbedder(MODEL_CACHE, offline=True)
    except ValueError as exc:
        raise SearchUnavailable(
            f"the model isn't in {MODEL_CACHE}: run python -m fraud_recovery policies build"
        ) from exc
    return load_index(folder, embedder)
