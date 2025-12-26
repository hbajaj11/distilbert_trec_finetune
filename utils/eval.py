from typing import List, Dict
import numpy as np

def accuracy(preds: List[int], labels: List[int]) -> float:
    preds = np.array(preds)
    labels = np.array(labels)
    return float((preds == labels).mean())

def macro_f1(preds: List[int], labels: List[int], num_classes: int) -> float:
    preds = np.array(preds)
    labels = np.array(labels)
    f1s = []
    for c in range(num_classes):
        tp = np.sum((preds == c) & (labels == c))
        fp = np.sum((preds == c) & (labels != c))
        fn = np.sum((preds != c) & (labels == c))
        denom = 2*tp + fp + fn
        f1 = 0.0 if denom == 0 else (2*tp)/denom
        f1s.append(f1)
    return float(np.mean(f1s))

def eval_distilbert_logits(logits: np.ndarray, labels: List[int]) -> Dict[str,float]:
    preds = logits.argmax(axis=-1).tolist()
    return {"accuracy": accuracy(preds, labels), "macro_f1": macro_f1(preds, labels, num_classes=len(set(labels)))}



