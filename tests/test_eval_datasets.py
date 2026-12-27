"""Gold labels decide every published number, so the rules that make them are tested."""
from evals.datasets import gold_needle, gold_sections, load_personal_in
from evals.metrics import alnum, answer_end_token, doc_rank, find_needle

INTRO = "You can change the settings for the picture and the sound."
DETAIL = "Configure the screen settings by using the following functions."
NOTE = "This function may not be supported depending on the model."
TITLES = {k: alnum(v) for k, v in {
    "intro": "Picture and Sound", "expert": "Advanced picture settings",
    "copy": "Advanced settings again", "other": "Advanced picture settings"}.items()}
TEXTS = {k: alnum(v) for k, v in {
    "intro": INTRO, "expert": f"{DETAIL} Sharpness. {NOTE}", "copy": "Nothing.",
    "other": "Unrelated section with the same title."}.items()}
ANSWER = f"{INTRO} {DETAIL} {NOTE}"


def test_named_section_wins_over_the_heading_page_the_answer_starts_on():
    assert gold_sections(ANSWER, "Picture > Advanced picture settings", TITLES, TEXTS) == ["expert"]


def test_without_a_named_section_the_one_with_most_of_the_answer_counts():
    assert gold_sections(ANSWER, "No such title", TITLES, TEXTS) == ["expert"]


def test_sections_repeating_the_whole_answer_count_too():
    texts = {**TEXTS, "copy": alnum(ANSWER)}
    assert gold_sections(ANSWER, "Advanced picture settings", TITLES, texts) == ["expert", "copy"]


def test_menu_path_before_the_answer_does_not_lose_the_question():
    assert gold_sections(f"Settings>Picture. {DETAIL}", "?", TITLES, TEXTS) == ["expert"]
    assert gold_sections("Words that no section contains at all.", "?", TITLES, TEXTS) == []


def test_needle_is_the_last_sentence_only_the_gold_section_has():
    assert gold_needle(ANSWER, ["expert"], TEXTS) == alnum(NOTE)
    texts = {**TEXTS, "copy": alnum(NOTE)}            # boilerplate found elsewhere is no proof
    assert gold_needle(ANSWER, ["expert"], texts) == alnum(DETAIL)
    assert gold_needle("Too short.", ["expert"], TEXTS) is None


def test_scoring_accepts_any_gold_document_and_only_gold_documents():
    assert doc_rank(["x", "b", "a"], ["a", "b"]) == 2
    texts = ["someone else pays Rs. 5,00,000", "limit Rs. 5,00,000"]
    count = lambda t: len(t.split())
    assert answer_end_token(texts, ["5,00,000"], count) == 5
    assert answer_end_token(texts, ["5,00,000"], count, [False, True]) == 8
    assert answer_end_token(texts, ["5,00,000"], count, [False, False]) is None


def test_zero_paise_are_the_same_amount():
    assert find_needle("paid 33,571.00 today", ["33,571"])
    assert find_needle("paid 33,571.00", ["Rs. 33,571", "33,571"])
    assert not find_needle("paid 33,571.50", ["33,571"])
    assert not find_needle("paid 33,571,000", ["33,571"])


def test_every_personal_answer_is_in_every_document_labelled_with_it():
    import fitz
    import openpyxl
    ds = load_personal_in()
    texts = {}
    for p in ds.docs_dir.iterdir():
        if p.suffix == ".pdf":
            texts[p.name] = "\n".join(page.get_text() for page in fitz.open(p))
        elif p.suffix == ".xlsx":
            rows = [r for ws in openpyxl.load_workbook(p, data_only=True) for r in ws.iter_rows(values_only=True)]
            texts[p.name] = "\n".join(" ".join(str(c) for c in r if c is not None) for r in rows)
    assert len(ds.questions) == 57
    for q in ds.questions:
        for doc in q.gold_docs:
            assert find_needle(texts[doc], q.needles), (q.id, doc)
