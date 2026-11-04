from col864_eval.grade import answers_equal, extract_boxed, grade_completion


def test_extracts_last_nested_boxed():
    text = r"first \boxed{1} then \boxed{\frac{1}{2}}"
    assert extract_boxed(text) == r"\frac{1}{2}"


def test_fraction_equivalence():
    assert answers_equal(r"\frac{1}{2}", r"\dfrac{1}{2}")
    assert answers_equal("0.5", r"\frac{1}{2}")
    assert not answers_equal(r"\frac{1}{3}", r"\frac{1}{2}")


def test_grade_completion():
    ok, pred = grade_completion(r"Therefore \boxed{42}.", "42")
    assert ok and pred == "42"
    ok, pred = grade_completion("no box here", "42")
    assert not ok and pred is None
