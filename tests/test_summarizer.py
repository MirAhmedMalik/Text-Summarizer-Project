"""
tests/test_summarizer.py
------------------------
Plain-Python test script for Phase 2 logic.
No pytest required -- run with:  python tests/test_summarizer.py

Tests:
  1. preprocess_text()       -- normalisation
  2. chunk_text()            -- chunking + coverage
  3. extractive_summary()    -- non-empty, shorter than source
  4. abstractive_summary()   -- offline smoke test (skips model download)
"""

import sys
import os
import io

# Force UTF-8 output on Windows so Unicode chars don't crash cp1252 terminals
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Make sure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.text_processor import (
    preprocess_text,
    chunk_text,
    extractive_summary,
)

# ── Sample texts ─────────────────────────────────────────────────────────────

ARTICLE = """
Artificial intelligence (AI) is transforming every sector of the global economy.
From healthcare to finance, organizations are deploying AI-powered tools to improve
efficiency, reduce costs, and deliver better outcomes. In the healthcare sector, AI
systems are now capable of detecting cancers in medical images with accuracy
comparable to human specialists. This has the potential to dramatically speed up
diagnosis and expand access to quality care in underserved regions.

In the financial industry, machine learning models are being used for fraud detection,
algorithmic trading, and personalized financial advice. Banks that have adopted AI
report significant reductions in fraudulent transactions and operational costs.
Meanwhile, robo-advisors are democratizing investment advice by providing low-cost
portfolio management to retail investors who previously could not afford it.

The transportation sector is also undergoing a revolution. Self-driving vehicles,
powered by deep neural networks and computer vision, are being tested on public roads
in multiple countries. Companies like Waymo and Tesla are at the forefront, promising
a future where road accidents — 90 percent of which are caused by human error —
could be dramatically reduced.

Education is another domain seeing rapid AI adoption. Intelligent tutoring systems
adapt learning materials in real time based on student performance, providing
personalized education at scale. Early studies suggest that students using AI tutors
show improved outcomes compared to traditional classroom instruction alone.

Despite these advances, the rise of AI raises serious ethical questions. Concerns
about bias in algorithmic decision-making, the displacement of workers through
automation, and the concentration of AI capabilities in a small number of powerful
corporations are all topics of intense public debate. Policymakers around the world
are working to develop regulatory frameworks that balance innovation with accountability.
"""

EMAIL = """
Hi Team,

Just a quick update on Project Alpha. We finished the design phase last Friday and
are now moving into development. The backend API is expected to be complete by the
end of next week. Please make sure your environments are up to date before the
integration sprint begins on Monday. Let me know if you have any questions.

Best,
Sarah
"""

PASS = "✅ PASS"
FAIL = "❌ FAIL"

errors = []

def check(condition: bool, label: str) -> None:
    status = PASS if condition else FAIL
    print(f"  {status}  {label}")
    if not condition:
        errors.append(label)


# ═══════════════════════════════════════════════════════════════════════════
print("\n── 1. preprocess_text ───────────────────────────────────────────────")
cleaned = preprocess_text("  Hello   \n\n\n\n  World!  \n")
check(cleaned == "Hello\n\nWorld!", "collapses excess blank lines")
check(cleaned.strip() == cleaned, "strips leading/trailing whitespace")

with_ctrl = "Hello\x00World\x01foo"
result = preprocess_text(with_ctrl)
check("\x00" not in result, "removes control characters")

# ═══════════════════════════════════════════════════════════════════════════
print("\n── 2. chunk_text ────────────────────────────────────────────────────")
short_text = "word " * 100
chunks = chunk_text(short_text, max_words=900)
check(len(chunks) == 1, "short text → single chunk")

long_text = "word " * 2000
chunks = chunk_text(long_text, max_words=900, overlap_words=50)
check(len(chunks) > 1, "long text → multiple chunks")
check(all(len(c.split()) <= 900 for c in chunks), "all chunks ≤ max_words")
# Verify coverage: total words in chunks ≥ original words (with overlap)
total_chunk_words = sum(len(c.split()) for c in chunks)
check(total_chunk_words >= int(len(long_text.split()) * 0.95), "chunk coverage ≥ 95% of source")

# ═══════════════════════════════════════════════════════════════════════════
print("\n── 3. extractive_summary (article) ──────────────────────────────────")
summary = extractive_summary(ARTICLE, ratio=0.3)
check(isinstance(summary, str) and len(summary) > 0, "returns non-empty string")
check(len(summary.split()) < len(ARTICLE.split()), "summary shorter than source")

src_sentences = ARTICLE.count(". ") + ARTICLE.count("? ") + ARTICLE.count("! ")
sum_sentences = summary.count(". ") + summary.count("? ") + summary.count("! ")
check(sum_sentences <= src_sentences, "fewer sentences than source")

print("\n── 4. extractive_summary (short email) ─────────────────────────────")
email_summary = extractive_summary(EMAIL, ratio=0.5)
check(isinstance(email_summary, str) and len(email_summary) > 0, "short text handled gracefully")

# ═══════════════════════════════════════════════════════════════════════════
print("\n── 5. abstractive_summary (offline smoke test) ──────────────────────")
print("  ℹ️  Skipping full model inference (requires internet + ~1.6 GB download).")
print("  ℹ️  Testing import and function signature only.")
try:
    from utils.text_processor import abstractive_summary, load_pipeline
    check(callable(abstractive_summary), "abstractive_summary is callable")
    check(callable(load_pipeline), "load_pipeline is callable")
except ImportError as e:
    check(False, f"import failed: {e}")

# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 60)
if errors:
    print(f"❌  {len(errors)} test(s) FAILED:")
    for e in errors:
        print(f"    • {e}")
    sys.exit(1)
else:
    print(f"✅  All tests passed!")
    sys.exit(0)
