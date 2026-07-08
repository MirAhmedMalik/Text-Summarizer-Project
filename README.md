<div align="center">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000" />
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/NLTK-154f5b?style=for-the-badge&logo=python&logoColor=white" />
  <br>
  <h1>🧠 Text Summarizer AI</h1>
  <p>A premium, lightning-fast text summarization web application powered by Hugging Face Transformers and NLTK.</p>
</div>

---

## ⚡ Features

- **Two Powerful Modes**:
  - ✨ **Abstractive Summarization:** Uses AI (BART/T5) to rewrite and generate insightful summaries.
  - 📌 **Extractive Summarization:** Uses NLTK word-frequency scoring to extract the most important original sentences instantly.
- **Ultra-Lightweight Models**: Features `Falconsai/text_summarization`, a blazing fast ~240MB model perfect for local inference. 
- **Auto-Chunking for Long Texts**: Seamlessly processes long documents (>1000 words) using overlapping word-chunks without breaking model token limits.
- **File Handling**: Upload `.txt` or `.pdf` files directly for instant summarization.
- **Live Stats & Compression**: Real-time word count, character count, and compression percentage badges.
- **Premium UI**: Designed with glassmorphism, animated gradients, and copy-friendly output formatting.

---

## 🤖 Supported Models

| Model | Size | Best For |
|---|---|---|
| `Falconsai/text_summarization` | ~240 MB | **Highly recommended**. Incredibly fast, high quality. |
| `facebook/bart-large-cnn` | ~1.6 GB | Premium quality, best for long articles. |
| `sshleifer/distilbart-cnn-12-6` | ~1.1 GB | Balanced speed and quality. |
| `t5-base` | ~850 MB | Versatile general-purpose processing. |
| `t5-small` | ~250 MB | Legacy fast T5 model. |
| `NLTK Extractive` | N/A | **Instant.** No models required — uses pure NLP logic. |

> *Note: Hugging Face models are downloaded automatically on the first run and cached locally. Subsequent runs are near-instant.*

---

## 🚀 Quick Start

### 1. Clone & Setup
```bash
git clone https://github.com/yourusername/TextSummerizer.git
cd TextSummerizer

# Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate   # Windows
source venv/bin/activate # macOS/Linux
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the App
```bash
streamlit run app.py
```
Open **http://localhost:8501** in your browser.

---

## 🗂️ Project Architecture

```text
TextSummerizer/
│
├── app.py                  # Streamlit entry point (UI & Routing)
├── requirements.txt        # Pinned dependencies (transformers == 4.44.2 for summarization)
│
└── utils/
    ├── __init__.py
    ├── text_processor.py   # Core NLP engine (NLTK + HF Pipelines + Chunking)
    └── pdf_handler.py      # Dual-fallback extraction (pdfplumber -> PyMuPDF)
```

---

## 📄 License
MIT License. Feel free to use, modify, and distribute this project.
