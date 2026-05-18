"""
ROUGE evaluation module for document summarization.
Computes ROUGE-1, ROUGE-2, and ROUGE-L metrics (F1-score, Precision, Recall)
on generated summaries vs. reference text summaries.
"""

import logging
from typing import List, Dict, Any
import numpy as np
from rouge_score import rouge_scorer

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def calculate_rouge_scores(predictions: List[str], references: List[str]) -> Dict[str, Dict[str, float]]:
    """
    Calculates ROUGE-1, ROUGE-2, and ROUGE-L scores for a set of predicted and reference summaries.

    Args:
        predictions: List of generated summary strings.
        references: List of ground-truth reference summary strings.

    Returns:
        A dictionary containing the mean precision, recall, and fmeasure for ROUGE-1, ROUGE-2, and ROUGE-L.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"Predictions size ({len(predictions)}) must match references size ({len(references)})"
        )
        
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    
    # Track raw scores
    scores_dict = {
        "rouge1": {"precision": [], "recall": [], "fmeasure": []},
        "rouge2": {"precision": [], "recall": [], "fmeasure": []},
        "rougeL": {"precision": [], "recall": [], "fmeasure": []}
    }
    
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for key in scores_dict:
            score = scores[key]
            scores_dict[key]["precision"].append(score.precision)
            scores_dict[key]["recall"].append(score.recall)
            scores_dict[key]["fmeasure"].append(score.fmeasure)
            
    # Calculate means
    aggregated_results = {}
    for key in scores_dict:
        aggregated_results[key] = {
            "precision": float(np.mean(scores_dict[key]["precision"])),
            "recall": float(np.mean(scores_dict[key]["recall"])),
            "fmeasure": float(np.mean(scores_dict[key]["fmeasure"]))
        }
        
    logger.info("ROUGE Metrics successfully computed:")
    for metric, values in aggregated_results.items():
        logger.info(
            f"  {metric.upper()} -> F1: {values['fmeasure'] * 100:.2f}% | "
            f"Precision: {values['precision'] * 100:.2f}% | Recall: {values['recall'] * 100:.2f}%"
        )
        
    return aggregated_results
