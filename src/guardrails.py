CLASSIFICATION_THRESHOLD=0.65
RETRIEVAL_THRESHOLD=0.35

def decide_action(classification_confidence: float, retrieval_similarity: float) -> str:
    if classification_confidence < CLASSIFICATION_THRESHOLD or retrieval_similarity < RETRIEVAL_THRESHOLD:
        return "ESCALATE_TO_HUMAN"
    return "AUTO_DRAFT_L1"
