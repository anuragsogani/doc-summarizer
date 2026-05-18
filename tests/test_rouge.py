"""
Unit tests for the ROUGE score evaluator module.
Validates score limits, identical text predictions, distinct text baselines,
and checks value errors under mismatching list shape sizes.
"""

import pytest
from src.evaluate import calculate_rouge_scores


def test_rouge_identical_texts():
    """
    Verifies that identical generated and reference summaries return
    exactly 100% (1.0) ROUGE precision, recall, and f1-score.
    """
    predictions = ["The quick brown fox jumps over the lazy dog."]
    references = ["The quick brown fox jumps over the lazy dog."]
    
    scores = calculate_rouge_scores(predictions, references)
    
    for metric in ["rouge1", "rouge2", "rougeL"]:
        assert scores[metric]["precision"] == 1.0
        assert scores[metric]["recall"] == 1.0
        assert scores[metric]["fmeasure"] == 1.0


def test_rouge_distinct_texts():
    """
    Verifies that completely distinct summaries return low but valid metrics
    bounded strictly between 0.0 and 1.0.
    """
    predictions = ["Artificial intelligence is transforming global hospital diagnostics."]
    references = ["Maritime shipping delays are boosting domestic rail shipping container logistics."]
    
    scores = calculate_rouge_scores(predictions, references)
    
    for metric in ["rouge1", "rouge2", "rougeL"]:
        assert 0.0 <= scores[metric]["precision"] <= 1.0
        assert 0.0 <= scores[metric]["recall"] <= 1.0
        assert 0.0 <= scores[metric]["fmeasure"] <= 1.0
        
    # Since texts are completely separate, ROUGE-2 should be exactly 0
    assert scores["rouge2"]["fmeasure"] == 0.0


def test_rouge_mismatch_sizes():
    """
    Verifies that calling the calculator with mismatching list sizes
    immediately raises a ValueError.
    """
    predictions = ["Summary A", "Summary B"]
    references = ["Reference A"]
    
    with pytest.raises(ValueError) as excinfo:
        calculate_rouge_scores(predictions, references)
        
    assert "must match references size" in str(excinfo.value)
