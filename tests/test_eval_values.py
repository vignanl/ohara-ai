"""The value check: right values in any spelling, and never a guess."""
import pytest

from evals.values import check_value, numbers

LAKH = ["Rs. 10,00,000"]
PREMIUM = ["Rs. 33,571"]
DUE = ["25-Apr-2024"]
PERIOD = ["Statement Period: 01-March-2024 to 31-March-2024", "01-March-2024 to 31-March-2024"]


@pytest.mark.parametrize("answer,needles", [
    ("The sum insured is ₹10,00,000.", LAKH), ("INR 10,00,000", LAKH), ("Rs 10 lakh", LAKH),
    ("**10 lakhs**", LAKH), ("1,000,000 rupees", LAKH), ("Rs. 1 million", LAKH), ("0.1 crore", LAKH),
    ("Rs. 1000 thousand", LAKH), ("Rs.10,00,000/-", LAKH), ("₹33,571.00", PREMIUM),
    ("You used 361 kWh.", ["361 Units"]), ("361kWh", ["361 Units"]), ("15182 units", ["15,182 kWh"]),
    ("Rs. 33,571 for 2024, covering 4 people (page 3)", PREMIUM),
    ("25 April 2024", DUE), ("April 25, 2024", DUE), ("25th of April 2024", DUE), ("2024-04-25", DUE),
    ("25/04/2024", DUE), ("25-Apr-24", DUE),
    ("From 1 March 2024 to 31 March 2024", PERIOD),
    ("PAN: ABCPN7843K.", ["ABCPN7843K"]), ("Ack 835291748230416", ["835291748230416"]),
    ("Call 1800 425 2255", ["1800-425-2255"]),
    ("It is a regular savings account.", ["Account Type: Regular Savings Account", "Regular Savings Account"]),
])
def test_right(answer, needles):
    assert check_value(answer, needles) == "hit"


@pytest.mark.parametrize("answer,needles", [
    ("", LAKH), ("I could not find it.", LAKH), ("Rs. 1,00,000", LAKH), ("Rs. 10,00,000,000", LAKH),
    ("10", LAKH), ("10 crore", LAKH), ("Rs. 33,571.50", PREMIUM), ("Rs. 1,33,571", PREMIUM),
    ("policy P/33571/01", PREMIUM), ("ID X33571", PREMIUM), ("33571-A", PREMIUM), ("33571ABC", PREMIUM),
    ("26 April 2024", DUE), ("25 April 2025", DUE), ("25 May 2024", DUE), ("2024-04-26", DUE),
    ("ABCPN7843L", ["ABCPN7843K"]), ("835291748230417", ["835291748230416"]),
    ("Current account", ["Whitefield Branch, Bengaluru"]),
])
def test_wrong(answer, needles):
    assert check_value(answer, needles) == "miss"


@pytest.mark.parametrize("answer,needles", [
    ("It is not Rs. 33,571, it is Rs. 40,000.", PREMIUM), ("It is not Rs. 33,571.", PREMIUM),
    ("Rs. 28,450 plus GST, so Rs. 33,571", PREMIUM), ("either 33,571 or 335", PREMIUM),
    ("Due 25 April 2024 or 28 April 2024", DUE), ("Not 25 April 2024", DUE), ("Due on 25 April", DUE),
    ("1 to 31 March 2024", PERIOD),
    ("ABCPN7843K or CSTPS4421M", ["ABCPN7843K"]), ("not ABCPN7843K", ["ABCPN7843K"]),
    ("The Whitefield one", ["Whitefield Branch, Bengaluru"]),
])
def test_unclear_is_said_not_guessed(answer, needles):
    assert check_value(answer, needles) == "unclear"


def test_not_in_an_earlier_sentence_is_harmless():
    assert check_value("This is not a tax bill. The premium is Rs. 33,571.", PREMIUM) == "hit"


def test_values_from_the_question_do_not_compete():
    q = "Is the premium for the Rs. 10,00,000 cover paid?"
    a = "The premium for the 10 lakh cover is Rs. 33,571."
    assert check_value(a, PREMIUM, q) == "hit"
    assert check_value(a, PREMIUM) == "unclear"


@pytest.mark.parametrize("text,value", [
    ("2 thousand", 2_000), ("2 lakh", 200_000), ("2 lakhs", 200_000), ("2 lac", 200_000), ("2 lacs", 200_000),
    ("2 million", 2_000_000), ("2 crore", 20_000_000), ("2 crores", 20_000_000), ("2.5 lakh", 250_000)])
def test_scales(text, value):
    assert [n[0] for n in numbers(text)] == [value]


def test_what_counts_as_a_competing_amount():
    amounts = {str(v) for v, amount, _ in numbers("99 100 1899 1900 2100 2101 5.5 1,000 3 lakh") if amount}
    assert amounts == {"100", "1899", "2101", "5.5", "1000", "300000"}


def test_a_date_needs_day_and_month_to_be_partly_right():
    assert check_value("Due in April", DUE) == "miss" and check_value("Within 25 days", DUE) == "miss"


def test_numbers_of_ten_digits_are_ids():
    assert check_value("Consumer 4120093847, bill 1,190.65", ["4120093847"]) == "hit"
    assert check_value("4120093847 or 4120093848", ["4120093847"]) == "unclear"


@pytest.mark.parametrize("source", ["tax_itr2_priya_2324.pdf", "[tax_itr2_priya_2324.pdf, bill_5000.xlsx]",
                                    "/docs/2324/bill-5000.csv", "`report 5000.md`"])
def test_cited_file_names_do_not_compete(source):
    assert check_value(f"It is Rs. 33,571. Source: {source}", PREMIUM) == "hit"


def test_a_value_only_in_a_file_name_is_not_an_answer():
    assert check_value("See bill-33571.pdf", PREMIUM) == "miss"
