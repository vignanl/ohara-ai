"""Questions that fit several people's documents get an answer from each."""
import pytest

from ohara.models import Chunk, RankedChunk
from ohara.prompt.builder import PromptBuilder, fits_several_documents


def _chunk(path, text):
    return RankedChunk(chunk=Chunk(id=path, doc_id=path, text=text, metadata={"source_path": path}),
                       vector_score=0.9, rerank_score=0.9)


BILLS = [
    _chunk("/home/me/bill_arjun_mar.pdf", "Consumer: Arjun Nair. March 2024. Meter reading: current 15,182. RR number 42."),
    _chunk("/home/me/bill_venkat_feb.pdf", "Consumer: Venkatesh. February 2024. Meter reading: current 22,692."),
]


@pytest.mark.parametrize("question", [
    "What is the current meter reading?",
    "What is the current meter reading, please?",      # a word found in no document is ignored
])
def test_question_that_names_no_document_fits_several(question):
    assert fits_several_documents(question, BILLS)


@pytest.mark.parametrize("question", [
    "What is Arjun's current meter reading?",
    "What is Arjun\u2019s current meter reading?",     # curly apostrophe
    "What is the meter reading for Venkat?",           # only in the file name
    "What was the meter reading in March?",
    "What is the RR number?",                          # only one bill has one
    "What is it?",                                     # nothing to go by
    "Who is Suresh?",
])
def test_question_that_points_to_one_document_does_not(question):
    assert not fits_several_documents(question, BILLS)


def test_several_pages_of_one_document_are_one_document():
    assert not fits_several_documents("What is the current meter reading?", [BILLS[0], BILLS[0]])
    assert not fits_several_documents("What is the current meter reading?", [])


@pytest.mark.parametrize("build", ["build_user_prompt", "build_extractive_prompt"])
def test_prompt_asks_for_each_document_only_when_needed(build):
    make = getattr(PromptBuilder(), build)
    vague = make("What is the current meter reading?", BILLS, [])
    assert "2 different documents: bill_arjun_mar.pdf, bill_venkat_feb.pdf." in vague
    assert "/home/me" not in vague
    assert "different documents" not in make("What is Arjun's current meter reading?", BILLS, [])


def test_summaries_are_left_alone():
    prompt = PromptBuilder().build_descriptive_prompt("Summarise the current meter reading", BILLS, [])
    assert "different documents" not in prompt
