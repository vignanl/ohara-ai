from mimamsa.pipeline.router import classify


def test_summary_queries():
    assert classify("summarize my insurance policy") == "summary"
    assert classify("give me an overview of this document") == "summary"
    assert classify("explain the main points") == "summary"
    assert classify("tell me about the refund section") == "summary"
    assert classify("can you generate a table summarizing all the income and deductions of last 6 months payslips") == "summary"
    assert classify("summarizing the key highlights") == "summary"
    assert classify("list all transactions from last 6 months") == "summary"
    assert classify("breakdown of my expenses across all invoices") == "summary"


def test_lookup_queries():
    assert classify("what is the wifi password?") == "lookup"
    assert classify("when does the warranty expire?") == "lookup"
    assert classify("who is the emergency contact?") == "lookup"
    assert classify("how much is the monthly fee?") == "lookup"


def test_conversational_queries():
    assert classify("hello") == "conversational"
    assert classify("hi there") == "conversational"
    assert classify("thanks") == "conversational"
    assert classify("thank you for the help") == "conversational"


def test_short_queries_are_conversational():
    assert classify("ok") == "conversational"
    assert classify("got it") == "conversational"


def test_false_positive_regressions():
    # "debrief" must NOT match the "brief" stem (no boundary before "brief")
    assert classify("can you debrief me on this topic") == "lookup"
    # "recall" must NOT match the "recap" stem
    assert classify("what is the recall policy for products?") == "lookup"
    # "install the" must NOT match the "all the" phrase
    assert classify("how do i install the application?") == "lookup"
    # "presummary" must NOT trigger whole-word "summary" match
    assert classify("where is the presummary section?") == "lookup"


def test_summary_inflected_forms():
    # stem "summariz" matches any inflected form
    assert classify("summarizing all payslips") == "summary"
    assert classify("I need you to summarize this contract") == "summary"
    # stem "describ" matches
    assert classify("please describe the coverage details") == "summary"
    # stem "highlight" matches
    assert classify("highlighting the key findings across all reports") == "summary"


def test_longer_queries_starting_with_single_word_greetings():
    # single-word conversational words at the start of a real query
    # must NOT suppress classification — the document query wins
    assert classify("help me summarize my payslips") == "summary"
    assert classify("hey can you describe the policy terms") == "summary"
