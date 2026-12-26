"""The search over the banks' policies: BM25 by hand, embeddings (faked here: no model download
in tests), reciprocal rank fusion, the saved index, and the evaluation's arithmetic."""

import json
import math
from importlib.resources import files

import numpy as np
import pytest

from fraud_recovery import bank_policies, retrieval
from fraud_recovery.bank_policies import Chunk, load_policy_book, parse_policy_book
from fraud_recovery.evals.retrieval import (
    SETS,
    TOO_LOOSE,
    Question,
    Report,
    check_questions,
    evaluate,
    load_questions,
    parse_questions,
)
from fraud_recovery.retrieval import (
    BM25,
    IndexOutOfDate,
    PolicyIndex,
    SearchUnavailable,
    build_index,
    fuse,
    load_index,
    searchable,
    tokens,
    unit,
)

VOCABULARY = ("zero", "late", "credit", "otp", "days")


class FakeEmbedder:
    """Counts a few words: texts that share them point the same way."""

    name = "fake-embedder"

    def __init__(self) -> None:
        self.queries: list[str] = []

    def _vector(self, text: str) -> np.ndarray:
        words = tokens(text)
        return np.array([words.count(tokens(w)[0]) for w in VOCABULARY], dtype=float) + 1e-3

    def documents(self, texts: list[str]) -> np.ndarray:
        return unit(np.array([self._vector(text) for text in texts]))

    def query(self, text: str) -> np.ndarray:
        self.queries.append(text)
        return unit(self._vector(text))


CHUNKS = [
    Chunk("hdfc", 5, 5, "6. Zero liability", "Zero liability if reported within three days."),
    Chunk("hdfc", 6, 6, "7. Limited liability", "A late report: the customer bears part."),
    Chunk("hdfc", 7, 8, "8. Reversal", "The bank will credit the amount within ten days."),
    Chunk("sbi", 31, 31, "4.6 Zero liability", "Zero liability for a late OTP fraud."),
]


def index() -> PolicyIndex:
    return build_index(CHUNKS, FakeEmbedder())


# ------------------------------------------------------------------ words and BM25


def test_words_are_lowercased_stemmed_and_spelt_one_way():
    assert tokens("The customer REPORTED it; reporting is the report") == [
        "custom",
        "report",
        "report",
        "report",
    ]
    assert tokens("unauthorised") == tokens("unauthorized") == ["unauthor"]
    assert tokens("authorisation authorisations") == tokens("authorization authorizations")


def test_bm25_gives_the_textbook_score():
    bm25 = BM25([["shadow", "credit"], ["credit"], ["bank"]])
    n, df, average = 3, 1, 4 / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    norm = 1.5 * (1 - 0.75 + 0.75 * 2 / average)
    assert bm25.scores(["shadow"]) == pytest.approx([idf * 2.5 / (1 + norm), 0, 0])
    # A word asked twice counts once; a word in no passage adds nothing.
    assert bm25.scores(["shadow", "shadow", "nowhere"]) == pytest.approx(bm25.scores(["shadow"]))


def test_bm25_prefers_a_rare_word_and_a_short_passage():
    bm25 = BM25([["credit", "shadow"], ["credit", "bank", "bank", "bank"], ["credit"], ["bank"]])
    scores = bm25.scores(["credit", "shadow"])
    assert scores[0] > scores[2] > scores[1] > scores[3] == 0
    repeated = BM25([["late", "x", "y"], ["late", "late", "late"]]).scores(["late"])
    assert repeated[1] > repeated[0]
    # Saturation: the third "late" adds less than the first did.
    assert repeated[1] < 3 * repeated[0]


def test_bm25_of_nothing_is_nothing():
    assert BM25([]).scores(["x"]).tolist() == []
    assert BM25([["a"]]).scores([]).tolist() == [0]


# ------------------------------------------------------------------ fusion and search


def test_fusion_adds_one_over_k_plus_rank():
    fused = fuse([[1, 2, 3], [3, 1]], k=60)
    assert fused == pytest.approx({1: 1 / 61 + 1 / 62, 2: 1 / 62, 3: 1 / 63 + 1 / 61})
    assert fuse([[7]]) == pytest.approx({7: 1 / (retrieval.RRF_K + 1)})
    assert fuse([[1, 2]], k=1) == pytest.approx({1: 1 / 2, 2: 1 / 3})


def test_search_looks_only_in_the_banks_own_policy():
    hits = index().search("hdfc", "zero liability late otp", k=10)
    assert {hit.chunk.policy for hit in hits} == {"hdfc"}
    assert len(hits) == 3
    assert index().search("icici", "zero liability") == []


def test_keywords_rank_only_passages_that_share_a_word():
    hits = index().search("hdfc", "credit", k=10, mode="keywords")
    assert [hit.chunk.first_page for hit in hits] == [7]
    assert hits[0].score > 0


def test_meaning_ranks_every_passage_by_cosine():
    embedder = FakeEmbedder()
    built = build_index(CHUNKS, embedder)
    hits = built.search("hdfc", "my report was late", k=10, mode="meaning")
    assert len(hits) == 3 and hits[0].chunk.first_page == 6  # the one about a late report
    assert hits[0].score == pytest.approx(1.0, abs=0.01)
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    assert embedder.queries == ["my report was late"]


def test_both_fuses_the_two_rankings():
    built = index()
    question = "credit within days"
    keywords = built.search("hdfc", question, k=10, mode="keywords")
    meaning = built.search("hdfc", question, k=10, mode="meaning")
    both = built.search("hdfc", question, k=10, mode="both")
    by_page = {hit.chunk.first_page: hit.score for hit in both}
    ranks = [[hit.chunk.first_page for hit in hits] for hits in (keywords, meaning)]
    for page, score in by_page.items():
        expected = sum(1 / (60 + r.index(page) + 1) for r in ranks if page in r)
        assert score == pytest.approx(expected)
    assert [hit.chunk.first_page for hit in both] == sorted(by_page, key=lambda p: -by_page[p])


def test_search_returns_at_most_k_and_breaks_ties_by_order():
    same = [Chunk("hdfc", page, page, "", "the same words") for page in (1, 2, 3)]
    built = build_index(same, FakeEmbedder())
    assert [hit.chunk.first_page for hit in built.search("hdfc", "same", k=2)] == [1, 2]
    assert len(built.search("hdfc", "same")) == 3 <= retrieval.RESULTS


class FixedEmbedder:
    """Gives each passage the vector it is told to."""

    name = "fixed-embedder"

    def __init__(self, passages: list[list[float]], question: list[float]) -> None:
        self.passages, self.question = passages, question

    def documents(self, texts: list[str]) -> np.ndarray:
        return unit(np.array(self.passages, dtype=float))

    def query(self, text: str) -> np.ndarray:
        return unit(np.array(self.question, dtype=float))


def test_a_tie_after_fusion_goes_to_the_passage_that_comes_first():
    # Keywords rank page 1 first, meaning ranks page 2 first: the same score after fusion.
    chunks = [
        Chunk("hdfc", 1, 1, "", "late fee late fee"),
        Chunk("hdfc", 2, 2, "", "a late fee charged on some other words"),
    ]
    built = build_index(chunks, FixedEmbedder([[0, 1], [1, 0]], question=[1, 0]))
    hits = built.search("hdfc", "late fee")
    assert hits[0].score == hits[1].score == 1 / 61 + 1 / 62
    assert [hit.chunk.first_page for hit in hits] == [1, 2]


def test_the_model_gets_its_search_instruction_with_the_question_only(monkeypatch):
    import fastembed

    seen: list[tuple[str, object]] = []

    class Model:
        def __init__(self, name, **options):
            pass

        def query_embed(self, text):
            seen.append(("query", text))
            yield np.array([3.0, 4.0])

        def passage_embed(self, texts):
            seen.append(("passages", texts))
            return iter([np.array([0.0, 2.0])])

    monkeypatch.setattr(fastembed, "TextEmbedding", Model)
    embedder = retrieval.FastEmbedder(retrieval.MODEL_CACHE)
    assert embedder.query("late fee").tolist() == pytest.approx([0.6, 0.8])  # unit length
    assert embedder.documents(["a passage"]).tolist() == [[0.0, 1.0]]
    retrieval.FastEmbedder(retrieval.MODEL_CACHE, query_prefix=False).query("late fee")
    assert seen == [
        ("query", "Represent this sentence for searching relevant passages: late fee"),
        ("passages", ["a passage"]),
        ("query", "late fee"),
    ]


def test_the_heading_is_searched_with_the_passage():
    assert (
        searchable(CHUNKS[0]) == "6. Zero liability\nZero liability if reported within three days."
    )
    assert searchable(Chunk("p", 1, 1, "", "text")) == "text"
    hits = index().search("hdfc", "reversal", k=1, mode="keywords")
    assert hits[0].chunk.section == "8. Reversal"


def test_an_index_needs_one_vector_per_passage():
    with pytest.raises(ValueError, match="one vector per chunk"):
        PolicyIndex(CHUNKS, np.zeros((2, 5)), FakeEmbedder())
    empty = build_index([], FakeEmbedder())
    assert empty.policies == set() and empty.search("hdfc", "zero") == []


# ------------------------------------------------------------------ saved on disk


def test_an_index_is_saved_and_loaded_unchanged(tmp_path):
    built = index()
    built.save(tmp_path)
    loaded = load_index(tmp_path, FakeEmbedder())
    assert loaded.chunks == built.chunks
    assert np.array_equal(loaded.vectors, built.vectors)
    assert loaded.search("hdfc", "late") == built.search("hdfc", "late")
    meta = json.loads((tmp_path / "chunks.json").read_text("utf-8"))
    assert meta["policies"]["hdfc"]["sha256"] == load_policy_book().policies["hdfc"].sha256
    assert meta["chunking"] == {
        "max_words": bank_policies.MAX_WORDS,
        "min_words": bank_policies.MIN_WORDS,
        "overlap_words": bank_policies.OVERLAP_WORDS,
    }


class OtherEmbedder(FakeEmbedder):
    name = "another-model"


def changed_book(pid: str, **changes):
    book = load_policy_book()
    policies = dict(book.policies)
    policies[pid] = policies[pid].model_copy(update=changes)
    return type(book)(policies=policies, _names=book._names)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda mp: None, "built with fake-embedder, not another-model"),
        (lambda mp: mp.setattr(bank_policies, "MAX_WORDS", 99), "passage sizes"),
        (lambda mp: mp.setattr(bank_policies, "OVERLAP_WORDS", 1), "passage sizes"),
        (
            lambda mp: mp.setattr(
                retrieval, "load_policy_book", lambda: changed_book("hdfc", sha256="0" * 64)
            ),
            "hdfc or its pages changed",
        ),
        (
            lambda mp: mp.setattr(
                retrieval, "load_policy_book", lambda: changed_book("sbi", pages=((1, 2),))
            ),
            "sbi or its pages changed",
        ),
        (
            lambda mp: mp.setattr(
                retrieval,
                "load_policy_book",
                lambda: parse_policy_book(
                    (files("fraud_recovery") / "data" / "bank_policies.toml")
                    .read_text("utf-8")
                    .replace('id = "hdfc"', 'id = "hdfcbank"')
                ),
            ),
            "hdfc or its pages changed",
        ),
    ],
)
def test_an_index_from_other_files_pages_or_settings_is_refused(
    tmp_path, monkeypatch, change, message
):
    index().save(tmp_path)
    change(monkeypatch)
    embedder = OtherEmbedder() if "another-model" in message else FakeEmbedder()
    with pytest.raises(IndexOutOfDate, match=message):
        load_index(tmp_path, embedder)


def test_an_out_of_date_index_is_a_search_that_is_not_set_up():
    assert issubclass(IndexOutOfDate, SearchUnavailable)


def test_the_default_index_says_how_to_set_it_up(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "POLICY_DATA", tmp_path)
    monkeypatch.setattr(retrieval, "MODEL_CACHE", tmp_path / "models")
    retrieval.default_index.cache_clear()
    try:
        with pytest.raises(SearchUnavailable, match="no index: run python -m fraud_recovery"):
            retrieval.default_index()
        index().save(tmp_path / "index")
        # The index is there but the model isn't, and it is never downloaded mid-chat.
        with pytest.raises(SearchUnavailable, match="the model isn't in"):
            retrieval.default_index()
    finally:
        retrieval.default_index.cache_clear()


def test_the_default_index_never_downloads_the_model(tmp_path, monkeypatch):
    import fastembed

    made = []

    class Recorder:
        def __init__(self, name, **options):
            made.append((name, options))

    monkeypatch.setattr(fastembed, "TextEmbedding", Recorder)
    monkeypatch.setattr(retrieval, "POLICY_DATA", tmp_path)
    monkeypatch.setattr(retrieval.FastEmbedder, "name", "fake-embedder")  # the saved one's
    index().save(tmp_path / "index")
    retrieval.default_index.cache_clear()
    try:
        assert retrieval.default_index().chunks == CHUNKS
        assert retrieval.default_index() is retrieval.default_index()  # loaded once
    finally:
        retrieval.default_index.cache_clear()
    assert made == [
        ("fake-embedder", {"cache_dir": str(retrieval.MODEL_CACHE), "local_files_only": True})
    ]


# ------------------------------------------------------------------ the evaluation


def question(*patterns: str, bank: str = "hdfc") -> Question:
    text = (
        f'[[question]]\nid = "q"\nbank = "{bank}"\nask = "a question"\nexpect = {list(patterns)!r}'
    )
    return parse_questions(text)[0]


def test_a_question_is_answered_by_a_passage_that_matches_every_pattern():
    q = question("zero liability", "(?:three|3) days")
    assert q.answered_by(Chunk("p", 1, 1, "", "Zero   LIABILITY\nwithin three days"))
    assert q.answered_by(Chunk("p", 1, 1, "Zero liability", "within 3 days"))  # heading counts
    assert not q.answered_by(Chunk("p", 1, 1, "", "zero liability within ten days"))


def test_recall_and_mrr():
    report = Report("both", {"a": 1, "b": 2, "c": 5, "d": 6, "e": None})
    assert report.recall == pytest.approx(3 / 5)
    assert report.mrr == pytest.approx((1 + 1 / 2 + 1 / 5 + 1 / 6) / 5)
    assert report.missed == ["d", "e"]
    assert Report("both").recall == 0 and Report("both").mrr == 0


def test_questions_that_cant_measure_anything_are_reported():
    built = index()
    many = [Chunk("hdfc", p, p, "", "zero") for p in range(TOO_LOOSE + 1)]
    loose = build_index(many, FakeEmbedder())
    assert check_questions(built, [question("nowhere")]) == {"q": "no passage answers it"}
    assert check_questions(built, [question("zero", bank="kotak")]) == {
        "q": "no passages for kotak"
    }
    assert check_questions(built, [question("zero liability")]) == {}
    assert check_questions(loose, [question("zero")]) == {
        "q": f"{TOO_LOOSE + 1} passages match: too loose"
    }


def test_evaluate_ranks_the_first_right_passage():
    text = (
        '[[question]]\nid = "hdfc.credit"\nbank = "hdfc"\nask = "credit within days"\n'
        "expect = ['credit the amount']\n"
        '[[question]]\nid = "hdfc.none"\nbank = "hdfc"\nask = "credit"\nexpect = [\'nothing\']\n'
    )
    report = evaluate(index(), parse_questions(text), "keywords")
    assert report.ranks == {"hdfc.credit": 1, "hdfc.none": None}


def test_the_mrr_looks_ten_deep():
    chunks = [Chunk("hdfc", p, p, "", f"credit {p}") for p in range(1, 8)]
    chunks[6] = Chunk("hdfc", 7, 7, "", "credit the amount back to the account")
    text = '[[question]]\nid = "q"\nbank = "hdfc"\nask = "credit"\nexpect = ["credit the amount"]'
    report = evaluate(build_index(chunks, FakeEmbedder()), parse_questions(text), "keywords")
    assert report.ranks == {"q": 7}
    assert report.recall == 0 and report.mrr == pytest.approx(1 / 7)


def test_duplicate_question_ids_are_refused():
    text = '[[question]]\nid = "x"\nbank = "b"\nask = "a"\nexpect = ["a"]\n'
    with pytest.raises(ValueError, match="duplicate"):
        parse_questions(text * 2)


@pytest.mark.parametrize("which", list(SETS))
def test_the_shipped_questions_name_banks_on_file(which):
    questions = load_questions(which)
    banks = set(load_policy_book().policies)
    assert questions
    for q in questions:
        assert q.bank in banks, q.id
        assert q.id.startswith(q.bank + "."), q.id
    other = {q.id for q in load_questions("check" if which == "tune" else "tune")}
    assert not other & {q.id for q in questions}
