"""
Hierarchical chunking and summarization module.
Splits massive texts (e.g. 50+ page PDFs) into semantic chunks,
summarizes individual chunks, and recursively reduces them into a cohesive final summary.
Supports formatting outputs as paragraphs, bullet points, or structured executive summaries.
"""

import logging
from typing import List, Any
import re

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def split_into_chunks(text: str, max_words: int = 600, overlap: int = 50) -> List[str]:
    """
    Splits text into overlapping chunks based on word count.

    Args:
        text: Raw document text string.
        max_words: Maximum number of words in each chunk.
        overlap: Number of overlapping words between consecutive chunks.

    Returns:
        A list of text chunks.
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]
        
    chunks = []
    stride = max_words - overlap
    
    # Ensure stride is positive to avoid infinite loop
    if stride <= 0:
        stride = max_words // 2
        
    for i in range(0, len(words), stride):
        chunk_words = words[i : i + max_words]
        chunks.append(" ".join(chunk_words))
        # Stop if we reached the end
        if i + max_words >= len(words):
            break
            
    logger.info(f"Split raw document ({len(words)} words) into {len(chunks)} overlapping chunks.")
    return chunks


class HierarchicalSummarizer:
    """
    Handles hierarchical (MapReduce) summarization for massive texts,
    integrating HuggingFace BART/DistilBART pipelines and post-processing formatting.
    """

    def __init__(self, model: Any, tokenizer: Any, device: str = "cpu"):
        """
        Initializes the summarizer with a loaded model, tokenizer, and active device.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        # Ensure model is on the correct device and in evaluation mode
        self.model.to(self.device)
        self.model.eval()

    def _summarize_single_chunk(self, chunk_text: str, max_length: int = 150, min_length: int = 40) -> str:
        """
        Summarizes a single text chunk using standard model generation.
        """
        inputs = self.tokenizer(
            chunk_text,
            max_length=1024,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Control generation params
        summary_ids = self.model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=max_length,
            min_length=min_length,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True
        )
        
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary.strip()

    def summarize(self, text: str, format_type: str = "paragraph", max_words: int = 600) -> str:
        """
        Performs hierarchical summarization on a document and formats the final output.

        Args:
            text: Raw input document text.
            format_type: Target output layout ('paragraph', 'bullet_points', 'executive_summary').
            max_words: Target word limit for individual chunks.

        Returns:
            The structured summary string.
        """
        if not text.strip():
            return "No content provided to summarize."
            
        # 1. Map phase: chunk and summarize individual pieces
        chunks = split_into_chunks(text, max_words=max_words)
        
        logger.info(f"Summarizing {len(chunks)} chunks in the Map phase...")
        chunk_summaries = []
        for idx, chunk in enumerate(chunks):
            logger.info(f"Summarizing chunk {idx + 1}/{len(chunks)}...")
            summary = self._summarize_single_chunk(chunk)
            chunk_summaries.append(summary)
            
        # 2. Reduce phase: recursively merge summaries if they don't fit a single context window
        reduced_text = " ".join(chunk_summaries)
        
        # If we have multiple chunk summaries, merge and summarize them to ensure high cohesion
        if len(chunks) > 1:
            logger.info("Reducing chunk summaries in the Hierarchical Reduce phase...")
            # If the merged summaries are still too long, chunk them again and summarize
            words_count = len(reduced_text.split())
            if words_count > max_words:
                return self.summarize(reduced_text, format_type=format_type, max_words=max_words)
            else:
                # Standard final reduction
                reduced_text = self._summarize_single_chunk(reduced_text, max_length=250, min_length=80)
                
        # 3. Post-processing formatting
        return self._format_output(reduced_text, format_type)

    def _format_output(self, text: str, format_type: str) -> str:
        """
        Formats raw model output based on the user's requested layout.
        """
        # Split text into sentences for bulleted extraction
        sentences = [s.strip() + "." for s in re.split(r'\.\s+', text) if s.strip()]
        
        # Clean up double dots from sentence split regex
        sentences = [s.replace("..", ".") for s in sentences]
        
        if format_type == "bullet_points":
            bullets = [f"• {s}" for s in sentences if len(s.split()) > 3]
            return "\n".join(bullets)
            
        elif format_type == "executive_summary":
            intro = " ".join(sentences[:2])
            bullets = [f"• {s}" for s in sentences[2:] if len(s.split()) > 3]
            
            exec_sum = (
                "### 💼 Executive Summary\n\n"
                f"{intro}\n\n"
                "#### 🔑 Core Takeaways\n"
            )
            if bullets:
                exec_sum += "\n".join(bullets)
            else:
                exec_sum += "• Key findings are synthesized in the primary summary paragraph above."
            return exec_sum
            
        # Default paragraph format
        return text
