from src.guardrails import decide_action
def test_low_classification_confidence_escalates():
    assert decide_action(0.64,0.9)=="ESCALATE_TO_HUMAN"
def test_low_retrieval_similarity_escalates():
    assert decide_action(0.9,0.34)=="ESCALATE_TO_HUMAN"
def test_thresholds_allow_draft():
    assert decide_action(0.65,0.35)=="AUTO_DRAFT_L1"
