"""
FastAPI application for the Automated Document Summarizer.
Exposes GET /health and POST /summarize endpoints.
Accepts raw text or multi-page PDF uploads, processes them hierarchically,
and returns structured summaries and performance latencies.
"""

import os
import time
import logging
import shutil
from typing import Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel, Field
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.pdf_extractor import extract_text_from_pdf
from src.chunker import HierarchicalSummarizer

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("summarizer_api")

app = FastAPI(
    title="Automated Document Summarizer API",
    description="High-performance document summarization API using BART with hierarchical chunking for 50+ page PDFs.",
    version="1.0.0"
)

# Global variables for model resources
tokenizer = None
model = None
device = "cpu"
summarizer = None


@app.on_event("startup")
def startup_event():
    """
    Startup lifecycle hook: Loads the fine-tuned Seq2Seq model and tokenizer,
    setting up the hierarchical summarizer once to avoid reload overhead.
    """
    global tokenizer, model, device, summarizer
    
    # Check device availability
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
        
    logger.info(f"Using compute device for summarization: {device}")
    
    model_dir = "models/pytorch_summarizer"
    fallback_model = "sshleifer/distilbart-cnn-6-6"
    
    if os.path.exists(model_dir):
        logger.info(f"Loading custom fine-tuned model weights from {model_dir}...")
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    else:
        logger.warning(
            f"Custom fine-tuned weights not found at {model_dir}. "
            f"Loading fallback model checkpoint: {fallback_model}..."
        )
        tokenizer = AutoTokenizer.from_pretrained(fallback_model)
        model = AutoModelForSeq2SeqLM.from_pretrained(fallback_model)
        
    # Setup the Hierarchical Summarizer
    summarizer = HierarchicalSummarizer(model=model, tokenizer=tokenizer, device=device)
    logger.info("Hierarchical Summarizer successfully configured and ready!")


class TextSummarizationResponse(BaseModel):
    summary: str = Field(..., description="The structured generated summary content.")
    original_word_count: int = Field(..., example=1200, description="Word count of the input source text.")
    summary_word_count: int = Field(..., example=250, description="Word count of the returned summary.")
    processing_time_ms: float = Field(..., example=4200.5, description="Time taken to summarize the document in milliseconds.")


@app.get("/health", tags=["Utilities"])
def health_check() -> Dict[str, str]:
    """
    Simple API health probe returning readiness status.
    """
    status = "ready" if summarizer is not None else "degraded (model loading)"
    return {"status": status}


@app.post("/summarize", response_model=TextSummarizationResponse, tags=["Summarization"])
async def summarize_document(
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
    format_type: str = Form("paragraph") # 'paragraph', 'bullet_points', 'executive_summary'
) -> TextSummarizationResponse:
    """
    Summarizes an uploaded PDF file or raw text and returns a formatted summary and metrics.
    """
    global summarizer
    if summarizer is None:
        logger.error("Summarizer tried to run before model loading completed.")
        raise HTTPException(
            status_code=503,
            detail="Summarizer service is currently initializing. Please try again shortly."
        )
        
    if not file and not text:
        logger.warning("Empty request received (no file and no text).")
        raise HTTPException(
            status_code=400,
            detail="You must provide either a raw text body or upload a PDF document."
        )
        
    source_text = ""
    temp_file_path = None
    
    try:
        start_time = time.perf_counter()
        
        # 1. Handle PDF upload
        if file:
            logger.info(f"Processing uploaded file: {file.filename}")
            if not file.filename.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid file type. Only PDF documents are supported for summary parsing."
                )
                
            # Create a temporary file to save the upload
            os.makedirs("tmp", exist_ok=True)
            temp_file_path = os.path.join("tmp", f"upload_{int(time.time())}_{file.filename}")
            
            with open(temp_file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
                
            # Extract text from PDF
            source_text = extract_text_from_pdf(temp_file_path)
            
        # 2. Handle raw text
        else:
            logger.info("Processing raw text input...")
            source_text = text.strip()
            
        original_words = len(source_text.split())
        logger.info(f"Document parsed successfully. Total word count: {original_words}")
        
        if original_words < 10:
            raise HTTPException(
                status_code=400,
                detail="Source text is too short to generate a meaningful summary (minimum 10 words required)."
            )
            
        # 3. Perform Hierarchical Summarization
        logger.info(f"Executing summarization with layout format: {format_type}...")
        summary_result = summarizer.summarize(source_text, format_type=format_type)
        
        summary_words = len(summary_result.split())
        end_time = time.perf_counter()
        
        processing_ms = (end_time - start_time) * 1000.0
        logger.info(f"Summarization complete! Summary words: {summary_words} | Processing time: {processing_ms:.2f}ms")
        
        return TextSummarizationResponse(
            summary=summary_result,
            original_word_count=original_words,
            summary_word_count=summary_words,
            processing_time_ms=processing_ms
        )
        
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Failed to summarize document: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal summarization engine failed: {str(e)}"
        )
    finally:
        # Clean up temporary file if it was created
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
                logger.info(f"Temporary file cleaned up: {temp_file_path}")
            except Exception as ce:
                logger.warning(f"Failed to delete temp file {temp_file_path}: {str(ce)}")
