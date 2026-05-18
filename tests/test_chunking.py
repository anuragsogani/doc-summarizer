"""
Unit tests for the MapReduce text chunking pipeline.
Validates exact chunk splits, word boundaries, small document sizes,
and overlap logic for long documents.
"""

from src.chunker import split_into_chunks


def test_chunking_small_document():
    """
    Verifies that a document smaller than max_words is not split
    and returns a list containing exactly the original text.
    """
    text = "This is a brief document containing exactly eight words."
    chunks = split_into_chunks(text, max_words=20)
    
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunking_large_document_split():
    """
    Verifies that a document larger than max_words is correctly
    split into multiple segments.
    """
    # Create a text with exactly 25 words
    words = [f"word{i}" for i in range(1, 26)]
    text = " ".join(words)
    
    # Split with max 10 words and 2 overlap
    chunks = split_into_chunks(text, max_words=10, overlap=2)
    
    # 25 words with max 10 and overlap 2:
    # Chunk 1: index 0 to 10 (words 1-10)
    # Stride = 10 - 2 = 8
    # Chunk 2: index 8 to 18 (words 9-18)
    # Chunk 3: index 16 to 25 (words 17-25)
    assert len(chunks) == 3
    assert chunks[0] == " ".join(words[0:10])
    assert chunks[1] == " ".join(words[8:18])
    assert chunks[2] == " ".join(words[16:25])


def test_chunking_overlap_verification():
    """
    Verifies that overlapping words are preserved correctly
    across chunk boundaries.
    """
    words = [str(i) for i in range(1, 16)]
    text = " ".join(words)
    
    # Max 8 words, overlap 3
    chunks = split_into_chunks(text, max_words=8, overlap=3)
    
    assert len(chunks) == 3
    # Stride = 8 - 3 = 5
    # Chunk 1: words 1 to 8 (index 0 to 8)
    # Chunk 2: words 6 to 13 (index 5 to 13)
    # Chunk 3: words 11 to 15 (index 10 to 15)
    assert chunks[0] == "1 2 3 4 5 6 7 8"
    assert chunks[1] == "6 7 8 9 10 11 12 13"
    assert chunks[2] == "11 12 13 14 15"
    
    # Overlapping boundary intersection words: "6 7 8"
    assert "6 7 8" in chunks[0]
    assert "6 7 8" in chunks[1]
