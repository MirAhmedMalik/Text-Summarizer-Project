"""
utils/text_processor.py
-----------------------
Core NLP engine for the Text Summarizer.

Provides:
  - preprocess_text()       : clean & normalise raw text
  - extractive_summary()    : NLTK frequency-based sentence ranking
  - chunk_text()            : split long text for model token limits
  - load_pipeline()         : cached Hugging Face pipeline loader
  - abstractive_summary()   : BART / T5 abstractive summarization
"""

from __future__ import annotations

import re
import heapq
import string
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

# ---------------------------------------------------------------------------
# One-time NLTK data downloads (silently skipped if already present)
# ---------------------------------------------------------------------------
for _pkg in ("punkt", "punkt_tab", "stopwords"):
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════
# 1. TEXT PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_text(text: str) -> str:
    """
    Normalise raw input text.

    Steps:
      - Collapse multiple blank lines / whitespace
      - Remove non-printable / control characters
      - Strip leading / trailing whitespace

    Args:
        text: Raw input string.

    Returns:
        Cleaned string ready for tokenisation.
    """
    # Remove non-printable control chars (keep newlines)
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E\u00A0-\uFFFF]", " ", text)
    # Collapse excessive whitespace on each line
    text = "\n".join(line.strip() for line in text.splitlines())
    # Collapse 3+ consecutive blank lines → 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _sentence_word_frequencies(text: str) -> dict[str, float]:
    """
    Compute normalised word frequencies (ignoring stopwords & punctuation).
    """
    stop_words = set(stopwords.words("english"))
    words = word_tokenize(text.lower())
    freq: dict[str, float] = {}
    for word in words:
        if word not in stop_words and word not in string.punctuation:
            freq[word] = freq.get(word, 0) + 1

    max_freq = max(freq.values(), default=1)
    return {w: f / max_freq for w, f in freq.items()}


# ═══════════════════════════════════════════════════════════════════════════
# 2. EXTRACTIVE SUMMARIZATION
# ═══════════════════════════════════════════════════════════════════════════

def extractive_summary(text: str, ratio: float = 0.3) -> str:
    """
    Return an extractive summary by selecting the highest-scoring sentences.

    Algorithm:
      1. Tokenise into sentences.
      2. Score each sentence by summing normalised word frequencies.
      3. Keep the top ``ceil(n * ratio)`` sentences in their original order.

    Args:
        text:  Cleaned input text.
        ratio: Fraction of sentences to keep (0.1 – 0.9).

    Returns:
        The selected sentences joined as a paragraph, or an error message
        if fewer than 3 sentences are found.
    """
    text = preprocess_text(text)
    sentences = sent_tokenize(text)

    if len(sentences) < 3:
        return text  # Nothing to summarise for very short inputs

    freq = _sentence_word_frequencies(text)

    # Score each sentence
    scores: dict[int, float] = {}
    for idx, sentence in enumerate(sentences):
        for word in word_tokenize(sentence.lower()):
            if word in freq:
                scores[idx] = scores.get(idx, 0) + freq[word]

    # Select top sentences
    n_keep = max(1, round(len(sentences) * ratio))
    top_indices = set(heapq.nlargest(n_keep, scores, key=scores.get))  # type: ignore[arg-type]

    # Reconstruct in original order
    summary = " ".join(
        sentences[i] for i in sorted(top_indices)
    )
    return summary


# ═══════════════════════════════════════════════════════════════════════════
# 3. TEXT CHUNKING  (for long documents)
# ═══════════════════════════════════════════════════════════════════════════

def chunk_text(
    text: str,
    max_words: int = 900,
    overlap_words: int = 50,
) -> List[str]:
    """
    Split ``text`` into overlapping word-level chunks.

    The overlap prevents the model from losing context at chunk boundaries.

    Args:
        text:          Input text (clean or raw).
        max_words:     Maximum words per chunk (stay under model token limit).
        overlap_words: Words carried over from previous chunk.

    Returns:
        List of text chunks, each at most ``max_words`` words long.
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks: List[str] = []
    start = 0
    step = max_words - overlap_words

    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step

    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# 4. ABSTRACTIVE SUMMARIZATION  (Hugging Face pipeline)
# ═══════════════════════════════════════════════════════════════════════════

import streamlit as st

@st.cache_resource(show_spinner=False)
def load_pipeline(model_name: str):
    """
    Load (or return cached) a Hugging Face ``summarization`` pipeline.
    Cached explicitly by Streamlit to never re-run or check network on UI interactions.
    """
    from transformers import pipeline  # lazy import — avoids slow startup
    return pipeline(
        "summarization",
        model=model_name,
        tokenizer=model_name,
    )


def abstractive_summary(
    text: str,
    model_name: str = "facebook/bart-large-cnn",
    max_length: int = 150,
    min_length: int = 40,
) -> str:
    """
    Generate an abstractive summary using a Hugging Face summarization model.

    Handles long texts automatically by:
      1. Chunking the input if it exceeds the safe word limit (~900 words).
      2. Summarising each chunk independently.
      3. Optionally condensing the merged chunk summaries into a final pass.

    Args:
        text:       Input text to summarise.
        model_name: HuggingFace model identifier.
        max_length: Maximum token length of the generated summary.
        min_length: Minimum token length of the generated summary.

    Returns:
        Generated summary string.

    Raises:
        RuntimeError: If the model pipeline fails.
    """
    text = preprocess_text(text)
    if not text.strip():
        return "⚠️ Input text is empty after preprocessing."

    # Clamp min_length so it never exceeds max_length
    min_length = min(min_length, max_length - 10)

    # Guard: if input is very short, cap max_length to avoid HF warning
    input_word_count = len(text.split())
    if input_word_count < max_length:
        max_length = max(min_length + 5, input_word_count // 2)
        min_length = min(min_length, max_length - 5)

    pipe = load_pipeline(model_name)

    # --- T5 models require a task prefix ---
    is_t5 = "t5" in model_name.lower()

    def _run(chunk: str) -> str:
        input_text = f"summarize: {chunk}" if is_t5 else chunk
        result = pipe(
            input_text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True,
        )
        return result[0]["summary_text"]  # type: ignore[index]

    chunks = chunk_text(text, max_words=900, overlap_words=50)

    if len(chunks) == 1:
        return _run(chunks[0])

    # Multi-chunk: summarise each chunk, then do a final merge pass
    chunk_summaries = [_run(c) for c in chunks]
    merged = " ".join(chunk_summaries)

    # Final condensation pass (only if merged text is still long enough)
    if len(merged.split()) > min_length:
        try:
            return _run(merged)
        except Exception:
            pass  # Fall back to merged chunk summaries

    return merged
