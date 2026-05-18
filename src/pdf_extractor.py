"""
PDF text extraction module using pdfplumber.
Extracts clean, normalized text from multi-page PDF documents page-by-page.
"""

import logging
from typing import List, Optional
import pdfplumber

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def extract_pages_from_pdf(pdf_path: str) -> List[str]:
    """
    Extracts text page-by-page from a PDF document.

    Args:
        pdf_path: The filesystem path to the PDF document.

    Returns:
        A list of clean string pages extracted from the PDF.
    """
    logger.info(f"Opening PDF document for text extraction: {pdf_path}")
    pages = []
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            logger.info(f"PDF successfully opened. Total pages to extract: {total_pages}")
            
            for page_idx, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    # Clean up multiple whitespaces and standard page artifacts
                    clean_text = "\n".join(
                        line.strip() for line in text.split("\n") if line.strip()
                    )
                    pages.append(clean_text)
                else:
                    logger.warning(f"No text extracted from page {page_idx + 1}/{total_pages}")
                    pages.append("")
                    
    except Exception as e:
        logger.error(f"Failed to extract text from PDF at {pdf_path}: {str(e)}")
        raise e
        
    return pages


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts and merges all text from a PDF document into a single cohesive string.

    Args:
        pdf_path: The filesystem path to the PDF document.

    Returns:
        Merged clean string text of the entire document.
    """
    pages = extract_pages_from_pdf(pdf_path)
    return "\n\n".join(p for p in pages if p)
