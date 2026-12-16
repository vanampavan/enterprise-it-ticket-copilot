from src.guardrails import evaluate_guardrails

def test_both_thresholds_must_pass():
    result=evaluate_guardrails(.91,.88,.61)
    assert result.action=="AUTO_DRAFTED" and result.classification_passed and result.retrieval_passed

def test_low_classifier_confidence_escalates():
    result=evaluate_guardrails(.64,.99,.90)
    assert result.action=="ESCALATE_TO_HUMAN" and not result.classification_passed

def test_low_or_missing_similarity_escalates():
    for similarity in (.3499,None):
        result=evaluate_guardrails(.99,.99,similarity)
        assert result.action=="ESCALATE_TO_HUMAN" and not result.retrieval_passed

def test_threshold_boundaries_are_inclusive():
    assert evaluate_guardrails(.65,.65,.35).action=="AUTO_DRAFTED"
