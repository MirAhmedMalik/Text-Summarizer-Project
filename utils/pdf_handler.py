"""
utils/pdf_handler.py
--------------------
File-extraction helpers for the Text Summarizer.

Provides:
  - extract_text_from_pdf()  : extract text from PDF (pdfplumber → PyMuPDF)
  - extract_text_from_txt()  : decode a plain-text uploaded file
"""

from __future__ import annotations

from typing import IO


# ═══════════════════════════════════════════════════════════════════════════
# PDF EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

def extract_text_from_pdf(file: IO[bytes]) -> str:
    """
    Extract plain text from an uploaded PDF file.

    Strategy:
      1. Try **pdfplumber** first (accurate layout-aware extraction).
      2. Fall back to **PyMuPDF** (fitz) if pdfplumber fails or yields nothing.

    Args:
        file: A file-like object (e.g. ``st.file_uploader`` result).

    Returns:
        Concatenated text of all pages.

    Raises:
        ValueError: If both libraries fail to extract any text.
    """
    # ── Attempt 1: pdfplumber ─────────────────────────────────────────────
    try:
        import pdfplumber
        import io

        file.seek(0)
        with pdfplumber.open(io.BytesIO(file.read())) as pdf:
            pages_text = [
                (page.extract_text() or "").strip()
                for page in pdf.pages
            ]
        text = "\n\n".join(p for p in pages_text if p)
        if text.strip():
            return text
    except Exception:
        pass  # Fall through to PyMuPDF

    # ── Attempt 2: PyMuPDF ────────────────────────────────────────────────
    try:
        import fitz  # PyMuPDF
        import io

        file.seek(0)
        doc = fitz.open(stream=file.read(), filetype="pdf")
        pages_text = [doc[i].get_text() for i in range(doc.page_count)]
        doc.close()
        text = "\n\n".join(p.strip() for p in pages_text if p.strip())
        if text.strip():
            return text
    except Exception:
        pass

    raise ValueError(
        "Could not extract text from the PDF. "
        "The file may be scanned/image-based or corrupted."
    )


# ═══════════════════════════════════════════════════════════════════════════
# PLAIN-TEXT EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

def extract_text_from_txt(file: IO[bytes]) -> str:
    """
    Decode and return the contents of an uploaded ``.txt`` file.

    Tries UTF-8 first, then falls back to latin-1 which never raises on any
    byte sequence.

    Args:
        file: A file-like object (e.g. ``st.file_uploader`` result).

    Returns:
        Decoded string content.
    """
    file.seek(0)
    raw = file.read()

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue

    # Last resort — replace undecodable bytes
    return raw.decode("utf-8", errors="replace")
