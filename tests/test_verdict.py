from testbed.verdict import verdict, with_verdict

HEAD = "# Title\n\n| Part | Result | Gate | |\n| --- | --- | --- | --- |\n| One | 3 of 3 | 3 | passed |\n"


def test_the_report_says_in_one_sentence_what_failed():
    assert verdict(HEAD) == "RESULT: all 1 checks passed."
    bad = HEAD + "| Two | 0 of 3 | 3 | **not passed** |\n"
    assert verdict(bad) == "RESULT: 1 of 2 checks FAILED: Two."
    assert with_verdict(bad).splitlines()[:3] == ["# Title", "", "**RESULT: 1 of 2 checks FAILED: Two.**"]
    assert "not complete" in verdict(bad + "**Not complete:** 2 questions failed.")
    assert "for you to judge" not in verdict(HEAD) and "you to judge" in verdict(HEAD + "| Three | x | y | **for you to judge** |")
