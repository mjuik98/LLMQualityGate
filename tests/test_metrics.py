from llm_eval_dashboard.metrics import exact_match, groundedness_overlap, json_validity, numeric_accuracy, token_f1

def test_exact_match_and_token_f1():
    assert exact_match("Paris", "paris") == 1.0
    assert token_f1("Apollo 11 landed on July 20, 1969.", "Apollo 11 landed in 1969.") < 1.0

def test_json_and_numeric_metrics():
    assert json_validity(["vendor", "amount"], '{"vendor":"Acme","amount":"10"}') == 1.0
    assert json_validity(["vendor", "amount"], '{"vendor":"Acme"}') == 0.0
    assert numeric_accuracy([20.0], "20%") == 1.0

def test_groundedness_overlap():
    context = "The Orion battery is rated for 12 hours of video playback."
    assert groundedness_overlap(context, "The battery is rated for 12 hours.") >= 0.6
