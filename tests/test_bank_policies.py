"""The banks' policies: the list of sources, downloading with hash checks, reading PDFs and
cutting them into passages."""

import hashlib
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pytest

from fraud_recovery import bank_policies
from fraud_recovery.bank_policies import (
    Chunk,
    PolicyBook,
    chunk_pages,
    fetch_policies,
    load_policy_book,
    normalise_bank,
    parse_policy_book,
    pdf_path,
    policy_chunks,
    read_pdf,
)

# Each policy's link must be on that bank's own site.
OFFICIAL = {
    "sbi": "sbi.co.in",
    "hdfc": "hdfc.bank.in",
    "kotak": "kotak.bank.in",
    "pnb": "pnb.bank.in",
    "canara": "canarabank.bank.in",
    "union": "unionbankofindia.bank.in",
    "idfcfirst": "idfcfirst.bank.in",
    "indusind": "indusind.bank.in",
    "federal": "federal.bank.in",
}


def tiny_pdf(pages: list[list[str]]) -> bytes:
    """A real PDF with these lines of text on each page (Helvetica), written by hand."""
    n = len(pages)
    page_ids = [4 + 2 * i for i in range(n)]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for pid, lines in zip(page_ids, pages, strict=True):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources "
            f"<< /Font << /F1 3 0 R >> >> /Contents {pid + 1} 0 R >>".encode()
        )
        ops = ["BT", "/F1 11 Tf", "14 TL", "50 750 Td"]
        ops += [f"({line.replace('(', '[').replace(')', ']')}) Tj T*" for line in lines]
        stream = "\n".join([*ops, "ET"]).encode("latin-1")
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


def policy_toml(pid: str = "test", sha: str = "0" * 64, extra: str = "", **fields) -> str:
    values = {
        "bank": "Test Bank",
        "aliases": '["test bank", "tb"]',
        "url": "https://www.testbank.example/policy.pdf",
    } | fields
    return (
        f'[[policy]]\nid = "{pid}"\nbank = "{values["bank"]}"\naliases = {values["aliases"]}\n'
        f'title = "Customer Protection Policy"\nversion = "v1"\nurl = "{values["url"]}"\n'
        f'sha256 = "{sha}"\nchecked_on = 2026-12-26\n{extra}\n'
    )


def one_policy(monkeypatch: pytest.MonkeyPatch, text: str) -> PolicyBook:
    book = parse_policy_book(text)
    monkeypatch.setattr(bank_policies, "load_policy_book", lambda: book)
    return book


# ------------------------------------------------------------------ the list of sources


def test_every_policy_comes_from_its_banks_own_site():
    book = load_policy_book()
    assert set(book.policies) == set(OFFICIAL)
    for pid, policy in book.policies.items():
        host = urlsplit(str(policy.url)).hostname or ""
        assert policy.url.scheme == "https", pid
        assert host == OFFICIAL[pid] or host.endswith("." + OFFICIAL[pid]), (pid, host)
        assert policy.checked_on >= date(2026, 12, 26)


def test_the_page_ranges_are_given_for_the_fraud_part():
    book = load_policy_book()
    # Federal's file is only that policy; every other one is cut to its part on fraud.
    assert {pid for pid, policy in book.policies.items() if policy.pages is None} == {"federal"}
    assert book.policies["sbi"].pages == ((17, 19), (29, 34))
    assert book.policies["sbi"].caution and "2021" in book.policies["sbi"].caution


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("HDFC Bank Ltd.", "hdfc"),
        ("the federal bank limited", "federal"),
        ("State Bank", "sbi"),
        ("SBI", "sbi"),
        ("Union Bank", "union"),
        ("IDFC First Bank", "idfcfirst"),
        ("Kotak Mahindra Bank Ltd", "kotak"),
        ("Bank of India", None),  # a different bank: Union Bank of India must not match
        ("ICICI Bank", None),  # no policy on file
        ("Punjab & Sind Bank", None),
    ],
)
def test_a_bank_is_matched_by_its_exact_name_only(name, expected):
    policy = load_policy_book().match(name)
    assert (policy.id if policy else None) == expected


def test_names_are_normalised():
    assert normalise_bank("  The HDFC Bank, Ltd.  ") == "hdfc bank"
    assert normalise_bank("Jammu & Kashmir Bank") == "jammu and kashmir bank"


def test_a_citation_names_the_bank_the_policy_and_its_version():
    policy = parse_policy_book(policy_toml()).policies["test"]
    assert policy.citation == "Test Bank, Customer Protection Policy (v1)"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (policy_toml() + policy_toml(), "duplicate policy id"),
        (policy_toml("a") + policy_toml("b", bank="Other Bank"), "names both a and b"),
        (policy_toml(url="http://www.testbank.example/p.pdf"), "must be https"),
        (policy_toml(extra="pages = [[5, 3]]"), "in order"),
        (policy_toml(extra="pages = [[1, 5], [5, 8]]"), "in order"),
        (policy_toml(extra="pages = [[0, 2]]"), "in order"),
        (policy_toml(extra="pages = []"), "at least 1"),
        (policy_toml(sha="abc"), "sha256"),
        (policy_toml(extra='nickname = "x"'), "nickname"),
    ],
)
def test_a_bad_list_is_refused(text, message):
    with pytest.raises(ValueError, match=message):
        parse_policy_book(text)


# ------------------------------------------------------------------ downloading

PDF = tiny_pdf([["1. Zero liability", "The customer has zero liability."]])
PDF_SHA = hashlib.sha256(PDF).hexdigest()


def transport(response: httpx.Response | None, seen: list[str]) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        assert response is not None, "no request was expected"
        return response

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_a_policy_is_downloaded_and_its_hash_checked(tmp_path, monkeypatch):
    book = one_policy(monkeypatch, policy_toml(sha=PDF_SHA))
    seen: list[str] = []
    results = fetch_policies(tmp_path, transport(httpx.Response(200, content=PDF), seen))
    assert [(r.policy, r.status, r.detail) for r in results] == [("test", "ok", "downloaded")]
    assert seen == ["https://www.testbank.example/policy.pdf"]
    assert pdf_path(tmp_path, book.policies["test"]).read_bytes() == PDF


def test_a_file_already_there_is_not_downloaded_again(tmp_path, monkeypatch):
    book = one_policy(monkeypatch, policy_toml(sha=PDF_SHA))
    path = pdf_path(tmp_path, book.policies["test"])
    path.parent.mkdir(parents=True)
    path.write_bytes(PDF)
    seen: list[str] = []
    results = fetch_policies(tmp_path, transport(None, seen))
    assert [(r.status, r.detail) for r in results] == [("ok", "already there")]
    assert seen == []


def test_a_wrong_file_already_there_is_not_used_and_is_downloaded_again(tmp_path, monkeypatch):
    book = one_policy(monkeypatch, policy_toml(sha=PDF_SHA))
    path = pdf_path(tmp_path, book.policies["test"])
    path.parent.mkdir(parents=True)
    path.write_bytes(b"%PDF- an old or broken copy")
    assert policy_chunks(tmp_path) == ([], ["test"])  # never cut into passages
    seen: list[str] = []
    results = fetch_policies(tmp_path, transport(httpx.Response(200, content=PDF), seen))
    assert [(r.status, r.detail) for r in results] == [("ok", "downloaded")]
    assert len(seen) == 1 and path.read_bytes() == PDF


def test_a_changed_file_is_kept_aside_and_not_used(tmp_path, monkeypatch):
    book = one_policy(monkeypatch, policy_toml(sha="f" * 64))
    results = fetch_policies(tmp_path, transport(httpx.Response(200, content=PDF), []))
    assert results[0].status == "changed"
    assert "update sha256, version and checked_on" in results[0].detail
    path = pdf_path(tmp_path, book.policies["test"])
    assert not path.exists()
    assert path.with_name("changed.pdf").read_bytes() == PDF
    assert policy_chunks(tmp_path) == ([], ["test"])


@pytest.mark.parametrize(
    ("response", "detail"),
    [
        (httpx.Response(200, content=b"<html>Access denied</html>"), "didn't return a PDF"),
        (httpx.Response(404), "404"),
    ],
)
def test_a_failed_download_is_reported(tmp_path, monkeypatch, response, detail):
    one_policy(monkeypatch, policy_toml(sha=PDF_SHA))
    results = fetch_policies(tmp_path, transport(response, []))
    assert results[0].status == "failed"
    assert detail in results[0].detail
    assert not any(tmp_path.rglob("*.pdf"))


# ------------------------------------------------------------------ reading a PDF


def test_a_pdf_is_read_page_by_page(tmp_path):
    path = tmp_path / "p.pdf"
    path.write_bytes(tiny_pdf([["one"], ["two"], ["three"], ["four"]]))
    assert [(n, text.strip()) for n, text in read_pdf(path)] == [
        (1, "one"),
        (2, "two"),
        (3, "three"),
        (4, "four"),
    ]
    assert [n for n, _ in read_pdf(path, ((1, 1), (3, 4)))] == [1, 3, 4]
    with pytest.raises(ValueError, match="has 4 pages, not 5"):
        read_pdf(path, ((3, 5),))


def test_only_a_policys_own_pages_are_cut_into_passages(tmp_path, monkeypatch):
    pdf = tiny_pdf(
        [
            ["Cheque collection: we pay interest for delays."],
            ["1. Zero liability: the customer has zero liability within three working days."],
            ["Lockers: rent is charged every year."],
        ]
    )
    sha = hashlib.sha256(pdf).hexdigest()
    book = one_policy(monkeypatch, policy_toml(sha=sha, extra="pages = [[2, 2]]"))
    path = pdf_path(tmp_path, book.policies["test"])
    path.parent.mkdir(parents=True)
    path.write_bytes(pdf)
    chunks, missing = policy_chunks(tmp_path)
    assert missing == []
    assert [(c.policy, c.pages, c.section) for c in chunks] == [("test", "page 2", "")]
    assert "zero liability within three working days" in chunks[0].text
    assert "Cheque" not in chunks[0].text and "Lockers" not in chunks[0].text


def test_a_missing_file_is_reported(tmp_path, monkeypatch):
    one_policy(monkeypatch, policy_toml(sha=PDF_SHA))
    assert policy_chunks(tmp_path) == ([], ["test"])


# ------------------------------------------------------------------ cutting into passages

HEADER = "Customer Protection Policy - Version 2"


def page(number: int, *lines: str) -> tuple[int, str]:
    """A page with a header, a page mark and a bare page number at the foot."""
    return number, "\n".join([HEADER, f"Page {number} of 9", *lines, str(number)])


def words(n: int, word: str = "word") -> str:
    return " ".join([word] * n)


def test_headers_footers_and_page_marks_are_dropped():
    pages = [page(1, "1. Scope", words(10, "a")), page(2, words(10, "b")), page(3, words(10, "c"))]
    text = " ".join(chunk.text for chunk in chunk_pages("p", pages))
    assert HEADER not in text and "Page" not in text
    assert text == f"1. Scope {words(10, 'a')} {words(10, 'b')} {words(10, 'c')}"


def test_a_header_on_two_pages_only_is_kept():
    pages = [page(1, words(5)), page(2, words(5))]
    assert HEADER in chunk_pages("p", pages)[0].text


def test_a_long_numbered_line_is_a_clause_not_a_heading():
    pages = [
        (
            1,
            "4. Zero liability\n"
            "5. The bank shall ensure that each one of its customers is told of the\nrisks.",
        )
    ]
    [chunk] = chunk_pages("p", pages)
    assert chunk.section == "4. Zero liability"


def test_table_of_contents_lines_are_dropped():
    pages = [
        (1, "Index :\n1) Introduction.......3\n2) Scope ……… 4\n6 ATM transactions 11"),
        (2, "Contents\nGrievances relating to ATMs 14-16"),
        (3, "1. Introduction\nThis policy covers unauthorised electronic transactions."),
    ]
    chunks = chunk_pages("p", pages)
    assert [chunk.text for chunk in chunks] == [
        "1. Introduction This policy covers unauthorised electronic transactions."
    ]
    assert chunks[0].pages == "page 3"


def test_passages_are_cut_at_clauses_and_named_after_their_heading(monkeypatch):
    monkeypatch.setattr(bank_policies, "MAX_WORDS", 12)
    monkeypatch.setattr(bank_policies, "MIN_WORDS", 3)
    pages = [
        (
            1,
            "6. Zero liability:\na) the bank is at fault\nb) a third party breach reported"
            " within three days\n7. Limited liability\na) the customer shared the OTP",
        )
    ]
    chunks = chunk_pages("p", pages)
    assert [(c.section, c.text) for c in chunks] == [
        ("6. Zero liability", "6. Zero liability: a) the bank is at fault"),
        ("6. Zero liability", "b) a third party breach reported within three days"),
        ("7. Limited liability", "7. Limited liability a) the customer shared the OTP"),
    ]
    assert all(len(c.text.split()) <= 12 for c in chunks)


def test_a_short_heading_joins_the_section_after_it(monkeypatch):
    monkeypatch.setattr(bank_policies, "MIN_WORDS", 5)
    pages = [(1, "5. Definitions\n6. Zero liability\nThe customer gets the full amount back.")]
    [chunk] = chunk_pages("p", pages)
    assert chunk.section == "6. Zero liability"
    assert chunk.text == "5. Definitions 6. Zero liability The customer gets the full amount back."


def test_a_long_clause_is_split_at_sentences_then_words(monkeypatch):
    monkeypatch.setattr(bank_policies, "MAX_WORDS", 6)
    pages = [(1, "one two three. four five six seven. " + words(14, "x"))]
    texts = [chunk.text for chunk in chunk_pages("p", pages)]
    assert texts == ["one two three.", "four five six seven.", words(6, "x"), words(6, "x"), "x x"]
    assert all(len(text.split()) <= 6 for text in texts)


def test_no_passage_spans_skipped_pages():
    pages = [
        (3, "4. Reporting\nReport the fraud at once to the bank."),
        (7, "The bank credits the amount within ten working days."),
    ]
    chunks = chunk_pages("p", pages)
    assert [(c.pages, c.section) for c in chunks] == [("page 3", "4. Reporting"), ("page 7", "")]
    # Without a heading either side: a line after the gap is not the clause before it going on.
    pages = [(3, "The bank shall credit the amount"), (7, "Lockers are rented every year.")]
    chunks = chunk_pages("p", pages)
    assert [(c.pages, c.text) for c in chunks] == [
        ("page 3", "The bank shall credit the amount"),
        ("page 7", "Lockers are rented every year."),
    ]


def test_a_clause_that_runs_over_a_page_cites_both_pages():
    pages = [(4, "a) The bank shall credit the amount"), (5, "within ten working days.")]
    [chunk] = chunk_pages("p", pages)
    assert chunk.pages == "pages 4-5"
    assert Chunk("p", 4, 4, "", "").pages == "page 4"


@pytest.mark.parametrize(
    ("overlap", "expected"),
    [
        (0, ["• All other SB accounts • Credit cards up to 5 lakh", "• 10,000 rupees"]),
        (
            7,
            [
                "• All other SB accounts • Credit cards up to 5 lakh",
                "• Credit cards up to 5 lakh • 10,000 rupees",  # the row is with its amount
            ],
        ),
        (6, ["• All other SB accounts • Credit cards up to 5 lakh", "• 10,000 rupees"]),
    ],
)
def test_a_passage_cut_when_full_starts_with_the_end_of_the_one_before(
    monkeypatch, overlap, expected
):
    monkeypatch.setattr(bank_policies, "MAX_WORDS", 12)
    monkeypatch.setattr(bank_policies, "OVERLAP_WORDS", overlap)
    pages = [(1, "• All other SB accounts\n• Credit cards up to 5 lakh\n• 10,000 rupees")]
    assert [chunk.text for chunk in chunk_pages("p", pages)] == expected


def test_the_overlap_never_makes_a_passage_too_long(monkeypatch):
    monkeypatch.setattr(bank_policies, "MAX_WORDS", 8)
    monkeypatch.setattr(bank_policies, "OVERLAP_WORDS", 8)
    pages = [(1, "a) one two\nb) three four\nc) five six seven")]
    texts = [chunk.text for chunk in chunk_pages("p", pages)]
    assert texts == ["a) one two b) three four", "b) three four c) five six seven"]
    assert all(len(text.split()) <= 8 for text in texts)


def test_policy_data_folders_are_kept_out_of_git():
    ignored = Path(".gitignore").read_text(encoding="utf-8")
    assert "data/local" in ignored
