"""
BART sequence-to-sequence fine-tuning pipeline.
Generates synthetic summarization datasets if needed, preprocesses inputs,
and fine-tunes the model using HuggingFace Trainer with memory-efficient gradient
checkpointing, ROUGE metric callbacks, and automated saving.
"""

import os
import json
import argparse
import logging
import random
from typing import Dict, List, Any
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    EarlyStoppingCallback
)
from src.evaluate import calculate_rouge_scores

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def generate_synthetic_data(output_dir: str = "data", num_samples: int = 150) -> None:
    """
    Generates high-quality synthetic document-summary pairs for training/testing
    if the CNN/DailyMail dataset is not available.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    topics = [
        "Artificial Intelligence in Healthcare",
        "Quarterly Financial Performance Review",
        "Climate Change Mitigation Strategies",
        "Cybersecurity Risk Assessment Protocols",
        "Global Supply Chain Logistics Optimization"
    ]
    
    bodies = [
        "The integration of advanced deep learning architectures in clinical diagnostic pipelines "
        "has significantly improved detection rates for chronic diseases. Researchers trained a large "
        "convolutional neural network on millions of high-resolution radiology scans. The resulting model "
        "demonstrated human-level sensitivity in identifying abnormalities, while reducing average diagnosis "
        "processing times from days to mere seconds. Hospital administrators are now planning pilot rollouts "
        "to validate these diagnostic models in real-time emergency settings, targeting lower operation costs.",
        
        "Our financial performance for the third quarter has exceeded analyst expectations across multiple divisions. "
        "Total revenue reached forty-two million dollars, representing a twelve percent year-over-year increase. "
        "This growth was primarily driven by strong enterprise subscription renewals and high adoption rates of "
        "our newly launched cloud analytical services. Operating profit margins remained highly stable at twenty-four "
        "percent, despite increased global infrastructure investments and expanded engineering hiring initiatives.",
        
        "Mitigating global temperature rise requires aggressive decarbonization policies across industrial domains. "
        "Governments are proposing new carbon taxation systems alongside major capital incentives for green technology. "
        "Renewable energy investments in solar and wind infrastructures have surged globally, providing clean electricity "
        "at cheaper pricing models than traditional coal alternatives. Experts stress that immediate grid-level storage "
        "batteries are needed to resolve power intermittency and stabilize distribution networks.",
        
        "An exhaustive security audit of company repositories has highlighted critical vulnerabilities in remote authentication "
        "gateways. Penetration testers successfully bypassed legacy protocols, gaining unauthorized local user privileges. "
        "Security engineers recommend immediate enforcement of hardware-backed multi-factor authentication and strict "
        "least-privilege access rules across all active accounts. A patching schedule is underway to resolve firmware "
        "abnormalities before external exposure risks increase.",
        
        "Geopolitical instability has introduced substantial delays in maritime transit routes, increasing global shipping "
        "costs. Logistics managers are utilizing intelligent routing software to identify backup domestic rail corridors. "
        "While sea container rates remain high, regional distribution warehouses are stocking up on critical components to "
        "prevent supply downtime. Businesses are shifting away from just-in-time delivery models to local inventory buffers."
    ]
    
    summaries = [
        "Deep learning diagnostic models demonstrated high sensitivity in radiology tests, leading hospital administrators "
        "to plan emergency room pilot deployments for real-time validation.",
        
        "Q3 revenues rose 12% to $42 million, beating expectations due to cloud enterprise subscriptions and solid "
        "operating margins of 24%.",
        
        "Decarbonization policies, carbon taxes, and record renewable solar and wind energy investments are driving "
        "sustainability, though grid battery storage remains vital.",
        
        "A security audit found critical remote authentication vulnerabilities. Engineers recommend immediate hardware MFA "
        "deployment and least-privilege policies.",
        
        "Logistics managers are shifting to domestic rail routing and local inventory buffers to counter maritime transit delays "
        "and rising container shipping rates."
    ]
    
    samples = []
    for i in range(num_samples):
        topic = random.choice(topics)
        idx = random.randint(0, len(bodies) - 1)
        # Inject topic to make unique
        text = f"Document regarding {topic}. " + bodies[idx]
        summary = summaries[idx]
        samples.append({"document": text, "summary": summary})
        
    # Split into train/test
    train_size = int(len(samples) * 0.8)
    train_data = samples[:train_size]
    test_data = samples[train_size:]
    
    with open(os.path.join(output_dir, "train.json"), "w") as f:
        json.dump(train_data, f, indent=2)
    with open(os.path.join(output_dir, "test.json"), "w") as f:
        json.dump(test_data, f, indent=2)
        
    logger.info(f"Generated synthetic summarization dataset: {len(train_data)} train, {len(test_data)} test samples.")


class SummarizationDataset(Dataset):
    """Dataset wrapper mapping raw document-summary dictionaries into tokenized token shapes."""
    def __init__(self, data: List[Dict[str, str]], tokenizer: Any, max_input_len: int = 1024, max_target_len: int = 128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        doc = str(item["document"])
        sum_text = str(item["summary"])
        
        # Tokenize inputs
        model_inputs = self.tokenizer(
            doc,
            max_length=self.max_input_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Tokenize targets (labels)
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                sum_text,
                max_length=self.max_target_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            
        labels_ids = labels["input_ids"].squeeze(0)
        # Replace padding token ids with -100 so they are ignored by CrossEntropyLoss
        labels_ids[labels_ids == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": model_inputs["input_ids"].squeeze(0),
            "attention_mask": model_inputs["attention_mask"].squeeze(0),
            "labels": labels_ids
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Document Summarization Fine-Tuning Script")
    parser.add_argument(
        "--model_name",
        type=str,
        default="sshleifer/distilbart-cnn-6-6", # Fallback default for fast CPU execution/test runs; production use "facebook/bart-large-cnn"
        help="Pretrained Seq2Seq model checkpoint"
    )
    parser.add_argument("--epochs", type=int, default=1, help="Number of fine-tuning epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Train/evaluation batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 1. Prep Dataset
    train_path = "data/train.json"
    test_path = "data/test.json"
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        logger.info("Local datasets not found. Generating premium synthetic documents...")
        generate_synthetic_data()
        
    with open(train_path, "r") as f:
        train_list = json.load(f)
    with open(test_path, "r") as f:
        test_list = json.load(f)

    # 2. Initialize Model/Tokenizer
    logger.info(f"Loading Seq2Seq tokenizer and model weights for: {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)

    # 3. Create Dataset instances
    train_dataset = SummarizationDataset(train_list, tokenizer)
    test_dataset = SummarizationDataset(test_list, tokenizer)

    # 4. Prepare Seq2Seq Data Collator (dynamically pads outputs)
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # Define ROUGE metric calculation inside trainer loop
    def compute_metrics(eval_pred) -> Dict[str, float]:
        predictions, labels = eval_pred
        
        # Decode predicted token ids
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        
        # Decode label ids, replacing -100 with padding token id
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        # Calculate ROUGE scores using evaluate module
        try:
            scores = calculate_rouge_scores(decoded_preds, decoded_labels)
            return {
                "rouge1": scores["rouge1"]["fmeasure"],
                "rouge2": scores["rouge2"]["fmeasure"],
                "rougeL": scores["rougeL"]["fmeasure"]
            }
        except Exception as e:
            logger.error(f"Failed to calculate metrics: {str(e)}")
            return {"rougeL": 0.0}

    # 5. Configure Training Arguments with Gradient Checkpointing
    logger.info("Configuring Seq2SeqTrainingArguments with memory savings...")
    training_args = Seq2SeqTrainingArguments(
        output_dir="checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="eval_rougeL",
        greater_is_better=True,
        logging_steps=10,
        report_to="none",
        gradient_checkpointing=True, # Critical memory efficiency optimization
        predict_with_generate=True, # Generate translations/summaries for metric scoring
        seed=args.seed
    )

    # 6. Initialize Seq2Seq Trainer
    logger.info("Initializing HuggingFace Seq2Seq Trainer...")
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)]
    )

    # 7. Start Fine-Tuning
    logger.info("Starting summarization fine-tuning...")
    trainer.train()
    logger.info("Fine-tuning complete!")

    # 8. Save best weights
    model_output_dir = "models/pytorch_summarizer"
    logger.info(f"Saving final fine-tuned model checkpoints to {model_output_dir}...")
    model.save_pretrained(model_output_dir)
    tokenizer.save_pretrained(model_output_dir)
    logger.info("All model artifacts saved successfully!")


if __name__ == "__main__":
    main()
