from router.demo import outcome


def test_outcome_names_each_routing_result():
    assert outcome(True, 1, 0) == "saved"
    assert outcome(True, 1, 1) == "saved"
    assert outcome(False, 0, 1) == "rescued"
    assert outcome(False, 1, 1) == "wasted"
    assert outcome(False, 1, 0) == "wasted"
    assert outcome(True, 0, 1) == "missed"


def test_outcome_is_none_when_both_models_fail():
    assert outcome(True, 0, 0) is None
    assert outcome(False, 0, 0) is None
