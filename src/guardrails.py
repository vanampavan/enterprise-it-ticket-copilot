"""Deterministic decision policy for safe ticket routing."""
from dataclasses import dataclass

@dataclass(frozen=True)
class GuardrailDecision:
    action: str
    classification_passed: bool
    retrieval_passed: bool

def evaluate_guardrails(category_confidence: float, priority_confidence: float,
                        max_sop_similarity: float | None,
                        classification_threshold: float = 0.65,
                        similarity_threshold: float = 0.35) -> GuardrailDecision:
    classification_passed = (category_confidence >= classification_threshold
                              and priority_confidence >= classification_threshold)
    retrieval_passed = (max_sop_similarity is not None
                        and max_sop_similarity >= similarity_threshold)
    return GuardrailDecision(
        action="AUTO_DRAFTED" if classification_passed and retrieval_passed else "ESCALATE_TO_HUMAN",
        classification_passed=classification_passed,
        retrieval_passed=retrieval_passed,
    )
