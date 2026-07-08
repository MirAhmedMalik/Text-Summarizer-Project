"""
app.py — Text Summarizer AI  (Premium UI)
==========================================
Run with:  streamlit run app.py
"""

import os
import streamlit as st

# Suppress Hugging Face console spam completely
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

@st.cache_resource(show_spinner=False)
def init_nltk():
    """Download NLTK dependencies exactly once per server start."""
    import nltk
    for pkg in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

# Initialize NLTK silently
init_nltk()

# ── Must be FIRST Streamlit call ─────────────────────────────────────────────
st.set_page_config(
    page_title="Text Summarizer AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding: 2rem 2.5rem 3rem !important; max-width: 1400px; }

/* ════════════════ SIDEBAR ════════════════ */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0a0a1a 0%, #0f0f2e 50%, #1a0a2e 100%) !important;
    border-right: 1px solid rgba(139,92,246,0.2);
}
[data-testid="stSidebar"] > div:first-child { padding: 1.5rem 1rem; }

.sidebar-logo {
    text-align: center;
    padding: 1rem 0 1.5rem;
    border-bottom: 1px solid rgba(139,92,246,0.2);
    margin-bottom: 1.5rem;
}
.sidebar-logo .logo-icon {
    font-size: 2.4rem;
    filter: drop-shadow(0 0 12px rgba(139,92,246,0.8));
}
.sidebar-logo h2 {
    font-size: 1.1rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0.4rem 0 0;
}
.sidebar-logo p {
    font-size: 0.72rem;
    color: #6b7280;
    margin: 0;
}

.section-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #6b7280;
    text-transform: uppercase;
    margin: 1.2rem 0 0.5rem;
    padding-left: 2px;
}

/* Override all sidebar text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div { color: #cbd5e1 !important; }

/* Sidebar selectbox & radio */
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] {
    background: rgba(139,92,246,0.08) !important;
    border: 1px solid rgba(139,92,246,0.3) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}
[data-testid="stSidebar"] [data-baseweb="radio"] [role="radio"] {
    background: rgba(139,92,246,0.15) !important;
    border-color: rgba(139,92,246,0.5) !important;
}

/* ════════════════ HERO BANNER ════════════════ */
.hero-banner {
    background: linear-gradient(135deg,
        rgba(124,58,237,0.15) 0%,
        rgba(37,99,235,0.12) 40%,
        rgba(16,185,129,0.08) 100%);
    border: 1px solid rgba(139,92,246,0.25);
    border-radius: 20px;
    padding: 2.2rem 2.5rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 250px; height: 250px;
    background: radial-gradient(circle, rgba(139,92,246,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-banner::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 30%;
    width: 180px; height: 180px;
    background: radial-gradient(circle, rgba(96,165,250,0.1) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa 0%, #60a5fa 55%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.15;
    margin: 0 0 0.5rem;
}
.hero-sub {
    font-size: 0.95rem;
    color: #94a3b8;
    margin: 0;
    max-width: 580px;
}
.hero-badges {
    display: flex;
    gap: 0.6rem;
    margin-top: 1.1rem;
    flex-wrap: wrap;
}
.hero-badge {
    background: rgba(139,92,246,0.12);
    border: 1px solid rgba(139,92,246,0.3);
    border-radius: 20px;
    padding: 0.3rem 0.85rem;
    font-size: 0.75rem;
    font-weight: 500;
    color: #c4b5fd;
}

/* ════════════════ PANEL CARDS ════════════════ */
.panel-card {
    background: rgba(15,23,42,0.6);
    border: 1px solid rgba(51,65,85,0.8);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    height: 100%;
    backdrop-filter: blur(8px);
}
.panel-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

/* ════════════════ TABS ════════════════ */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(15,23,42,0.5);
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
    border: 1px solid rgba(51,65,85,0.6);
    margin-bottom: 1rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    font-size: 0.85rem;
    font-weight: 500;
    padding: 0.4rem 1.1rem;
    color: #94a3b8 !important;
    background: transparent !important;
    border: none !important;
    transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(124,58,237,0.5), rgba(37,99,235,0.4)) !important;
    color: #e2e8f0 !important;
    box-shadow: 0 2px 8px rgba(124,58,237,0.3);
}

/* ════════════════ TEXTAREA ════════════════ */
textarea {
    background: rgba(15,23,42,0.8) !important;
    border: 1px solid rgba(51,65,85,0.8) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    line-height: 1.6 !important;
    transition: border-color 0.2s !important;
    resize: none !important;
}
textarea:focus {
    border-color: rgba(139,92,246,0.6) !important;
    box-shadow: 0 0 0 3px rgba(139,92,246,0.12) !important;
}

/* ════════════════ FILE UPLOADER ════════════════ */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(139,92,246,0.3) !important;
    border-radius: 14px !important;
    background: rgba(139,92,246,0.04) !important;
    transition: border-color 0.2s, background 0.2s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(139,92,246,0.6) !important;
    background: rgba(139,92,246,0.08) !important;
}
[data-testid="stFileUploader"] label { color: #94a3b8 !important; }

/* ════════════════ STAT PILLS ════════════════ */
.stat-row {
    display: flex;
    gap: 0.6rem;
    margin: 0.7rem 0 1rem;
    flex-wrap: wrap;
    align-items: center;
}
.stat-pill {
    background: rgba(30,41,59,0.9);
    border: 1px solid rgba(51,65,85,0.8);
    border-radius: 20px;
    padding: 0.22rem 0.75rem;
    font-size: 0.76rem;
    color: #94a3b8;
    display: flex;
    align-items: center;
    gap: 0.3rem;
}
.stat-pill strong { color: #a78bfa; }
.stat-pill.green strong { color: #34d399; }
.stat-pill.blue  strong { color: #60a5fa; }
.stat-pill.rose  strong { color: #fb7185; }

/* ════════════════ BUTTONS ════════════════ */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #7c3aed 0%, #2563eb 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.65rem 1.5rem !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    width: 100% !important;
    letter-spacing: 0.02em !important;
    box-shadow: 0 4px 15px rgba(124,58,237,0.4) !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
}
div[data-testid="stButton"] > button:hover {
    opacity: 0.9 !important;
    box-shadow: 0 6px 20px rgba(124,58,237,0.55) !important;
    transform: translateY(-1px) !important;
}
div[data-testid="stButton"] > button:active {
    transform: translateY(0) !important;
}

/* ════════════════ OUTPUT CARD ════════════════ */
.output-card {
    background: linear-gradient(160deg,
        rgba(15,23,42,0.95) 0%,
        rgba(10,10,30,0.95) 100%);
    border: 1px solid rgba(139,92,246,0.25);
    border-radius: 16px;
    padding: 1.8rem 2rem;
    line-height: 1.85;
    font-size: 0.96rem;
    color: #e2e8f0;
    letter-spacing: 0.01em;
    position: relative;
    overflow: hidden;
}
.output-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #7c3aed, #2563eb, #0891b2);
}
.output-placeholder {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 3rem 1rem;
    gap: 0.8rem;
}
.output-placeholder .ph-icon { font-size: 2.8rem; opacity: 0.3; }
.output-placeholder .ph-text {
    color: #334155;
    font-size: 0.95rem;
    font-style: italic;
}

/* ════════════════ COMPRESSION BAR ════════════════ */
.compression-bar-wrap {
    margin: 1rem 0 0.5rem;
}
.compression-bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.76rem;
    color: #64748b;
    margin-bottom: 0.35rem;
}
.compression-bar-track {
    background: rgba(30,41,59,0.8);
    border-radius: 8px;
    height: 6px;
    overflow: hidden;
    border: 1px solid rgba(51,65,85,0.6);
}
.compression-bar-fill {
    height: 100%;
    border-radius: 8px;
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    transition: width 0.5s ease;
}

/* ════════════════ COPY BOX ════════════════ */
.stExpander {
    border: 1px solid rgba(51,65,85,0.6) !important;
    border-radius: 12px !important;
    background: rgba(15,23,42,0.5) !important;
    margin-top: 0.8rem !important;
}
.stExpander [data-testid="stExpanderToggle"] {
    font-size: 0.8rem !important;
    color: #64748b !important;
}

/* ════════════════ ALERTS ════════════════ */
.stAlert { border-radius: 12px !important; }
[data-testid="stNotification"] { border-radius: 12px !important; }

/* ════════════════ DIVIDER ════════════════ */
hr { border-color: rgba(51,65,85,0.4) !important; margin: 1.5rem 0 !important; }

/* ════════════════ SLIDER ════════════════ */
[data-testid="stSlider"] [data-testid="stTickBar"] { display: none; }
[data-testid="stSlider"] > div > div > div > div {
    background: linear-gradient(90deg, #7c3aed, #2563eb) !important;
}

/* scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: rgba(15,23,42,0.5); }
::-webkit-scrollbar-thumb { background: rgba(139,92,246,0.4); border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="logo-icon">🧠</div>
        <h2>Text Summarizer AI</h2>
        <p>Powered by Hugging Face Transformers</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Model ──
    st.markdown('<div class="section-label">🤖 Model</div>', unsafe_allow_html=True)
    model_choice = st.selectbox(
        "Model", label_visibility="collapsed",
        options=[
            "Falconsai/text_summarization",
            "facebook/bart-large-cnn",
            "sshleifer/distilbart-cnn-12-6",
            "t5-base",
            "t5-small",
        ],
        format_func=lambda x: {
            "Falconsai/text_summarization":    "⚡ FalconsAI (Ultra-light, best!)",
            "facebook/bart-large-cnn":        "🏆 BART Large CNN",
            "sshleifer/distilbart-cnn-12-6":  "⚖️ DistilBART 12-6",
            "t5-base":                         "🔬 T5 Base",
            "t5-small":                        "🏎️ T5 Small",
        }.get(x, x),
    )

    MODEL_INFO = {
        "Falconsai/text_summarization":  ("~240 MB",  "Incredibly fast & accurate"),
        "facebook/bart-large-cnn":       ("~1.6 GB",  "Best quality, slowest"),
        "sshleifer/distilbart-cnn-12-6": ("~1.1 GB",  "Great balance"),
        "t5-base":                        ("~850 MB",  "Versatile, general"),
        "t5-small":                       ("~250 MB",  "Legacy fast T5"),
    }
    size, desc = MODEL_INFO.get(model_choice, ("?", ""))
    st.markdown(
        f'<div style="font-size:0.75rem;color:#64748b;margin:-0.3rem 0 0.8rem;padding-left:2px;">'
        f'💾 {size} &nbsp;•&nbsp; {desc}</div>',
        unsafe_allow_html=True,
    )

    # ── Mode ──
    st.markdown('<div class="section-label">🔬 Mode</div>', unsafe_allow_html=True)
    summ_mode = st.radio(
        "Mode", label_visibility="collapsed",
        options=["✨ Abstractive (AI-generated)", "📌 Extractive (Key sentences)"],
    )
    is_abstractive = summ_mode.startswith("✨")

    st.markdown(
        f'<div style="font-size:0.75rem;color:#64748b;margin:-0.2rem 0 0.8rem;padding-left:2px;">'
        + ("AI rewrites the content in new words." if is_abstractive
           else "Picks the most important existing sentences.")
        + "</div>",
        unsafe_allow_html=True,
    )

    # ── Length ──
    st.markdown('<div class="section-label">📏 Length Control</div>', unsafe_allow_html=True)
    if is_abstractive:
        max_length = st.slider("Max tokens", 50, 500, 150, 10)
        min_length = st.slider("Min tokens",  10, 200,  40,  5)
        ratio      = 0.3
    else:
        ratio      = st.slider("Sentence ratio", 0.10, 0.90, 0.30, 0.05,
                               help="0.3 = keep top 30% of sentences")
        max_length = 150
        min_length = 40

    # ── Footer ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="border-top:1px solid rgba(139,92,246,0.15);padding-top:1rem;
                font-size:0.7rem;color:#374151;text-align:center;line-height:1.6">
        Models auto-download on first use<br>and are cached locally.<br><br>
        Phase 3 of 4 complete ✅
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# HERO
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🧠 Text Summarizer AI</div>
    <p class="hero-sub">
        Transform long documents into concise, insightful summaries using
        state-of-the-art BART &amp; T5 models — paste text or upload PDF/TXT files.
    </p>
    <div class="hero-badges">
        <span class="hero-badge">🤗 Hugging Face Transformers</span>
        <span class="hero-badge">📄 PDF &amp; TXT Support</span>
        <span class="hero-badge">⚡ Extractive + Abstractive</span>
        <span class="hero-badge">🔒 Runs Locally</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT  —  Input (left) | Output (right)
# ════════════════════════════════════════════════════════════════════════════
col_in, col_out = st.columns([1, 1], gap="large")

# ──────────────────────────────────────────────────────────────────────────
# LEFT: Input panel
# ──────────────────────────────────────────────────────────────────────────
with col_in:
    st.markdown('<div class="panel-title">📥 INPUT</div>', unsafe_allow_html=True)

    tab_paste, tab_upload = st.tabs(["✏️  Paste Text", "📂  Upload File"])

    input_text   = ""
    source_label = ""

    # ── Tab 1: Paste ──────────────────────────────────────────────────────
    with tab_paste:
        user_text = st.text_area(
            "Input text",
            label_visibility="collapsed",
            placeholder=(
                "Paste your article, report, email, or research paper here…\n\n"
                "Tip: Works best with 100+ words.\n"
                "Tip: Use Extractive mode for instant results (no download needed)."
            ),
            height=300,
        )

        # Live stats
        paste_words = len(user_text.split()) if user_text.strip() else 0
        paste_sents = 0
        if user_text.strip():
            from nltk.tokenize import sent_tokenize as _st
            paste_sents = len(_st(user_text))

        chars = len(user_text)
        st.markdown(
            f'<div class="stat-row">'
            f'<div class="stat-pill">📝 Words: <strong>{paste_words:,}</strong></div>'
            f'<div class="stat-pill blue">🔤 Chars: <strong>{chars:,}</strong></div>'
            f'<div class="stat-pill green">💬 Sentences: <strong>{paste_sents}</strong></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        btn_paste = st.button("✨  Summarize Text", key="btn_paste", use_container_width=True)

        if btn_paste:
            if not user_text.strip():
                st.warning("⚠️ Please paste some text before summarizing.")
            else:
                input_text   = user_text
                source_label = "pasted text"

    # ── Tab 2: Upload ─────────────────────────────────────────────────────
    with tab_upload:
        st.markdown(
            '<p style="font-size:0.82rem;color:#64748b;margin-bottom:0.8rem;">'
            'Supports <strong style="color:#a78bfa">.txt</strong> and '
            '<strong style="color:#a78bfa">.pdf</strong> (text-based, not scanned images)</p>',
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Upload file", type=["txt", "pdf"],
            label_visibility="collapsed",
        )

        if uploaded_file:
            kb = uploaded_file.size / 1024
            mb = kb / 1024
            size_str = f"{mb:.2f} MB" if mb >= 1 else f"{kb:.1f} KB"
            icon = "📄" if uploaded_file.name.lower().endswith(".pdf") else "📝"
            st.markdown(
                f'<div style="background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.3);'
                f'border-radius:10px;padding:0.7rem 1rem;margin:0.5rem 0;">'
                f'<span style="font-size:1.2rem">{icon}</span> '
                f'<strong style="color:#34d399">{uploaded_file.name}</strong>'
                f'<span style="float:right;color:#64748b;font-size:0.8rem">{size_str}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if kb > 5120:
                st.warning("⚠️ Large file (>5 MB) — processing may take a moment.")

        st.markdown("<br>", unsafe_allow_html=True)
        btn_upload = st.button("📂  Summarize File", key="btn_upload", use_container_width=True)

        if btn_upload:
            if not uploaded_file:
                st.warning("⚠️ Please upload a file first.")
            else:
                from utils.pdf_handler import extract_text_from_pdf, extract_text_from_txt
                try:
                    with st.spinner(f"📖 Reading **{uploaded_file.name}**…"):
                        if uploaded_file.name.lower().endswith(".pdf"):
                            input_text = extract_text_from_pdf(uploaded_file)
                        else:
                            input_text = extract_text_from_txt(uploaded_file)
                    source_label = uploaded_file.name
                    if not input_text.strip():
                        st.error("❌ No readable text found. The file may be image-based.")
                        input_text = ""
                except ValueError as e:
                    st.error(f"❌ {e}")
                except Exception as e:
                    st.error(f"❌ Unexpected error: {e}")


# ──────────────────────────────────────────────────────────────────────────
# RIGHT: Output panel
# ──────────────────────────────────────────────────────────────────────────
with col_out:
    st.markdown('<div class="panel-title">📋 SUMMARY OUTPUT</div>', unsafe_allow_html=True)

    # ── Placeholder ───────────────────────────────────────────────────────
    if not input_text.strip():
        st.markdown("""
        <div class="output-card">
            <div class="output-placeholder">
                <div class="ph-icon">✦</div>
                <div class="ph-text">Your summary will appear here</div>
                <div style="font-size:0.75rem;color:#1e293b;margin-top:0.3rem">
                    Paste text or upload a file, then click Summarize
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        # ── Run summarization ─────────────────────────────────────────────
        mode_label = "Abstractive" if is_abstractive else "Extractive"
        model_short = model_choice.split("/")[-1]

        spinner_text = (
            f"⚙️ Running **{mode_label}** summarization with `{model_short}`…\n\n"
            if is_abstractive else
            f"⚙️ Running **Extractive** analysis…"
        )

        with st.spinner(spinner_text):
            try:
                if is_abstractive:
                    from utils.text_processor import abstractive_summary
                    summary = abstractive_summary(
                        input_text,
                        model_name=model_choice,
                        max_length=max_length,
                        min_length=min_length,
                    )
                else:
                    from utils.text_processor import extractive_summary
                    summary = extractive_summary(input_text, ratio=ratio)
                success = True
            except Exception as e:
                summary = str(e)
                success = False

        if success:
            # ── Stats ──────────────────────────────────────────────────────
            src_w  = len(input_text.split())
            sum_w  = len(summary.split())
            comp   = max(0, round((1 - sum_w / max(src_w, 1)) * 100))

            st.markdown(
                f'<div class="stat-row">'
                f'<div class="stat-pill">📄 Source: <strong>{src_w:,} words</strong></div>'
                f'<div class="stat-pill blue">📋 Summary: <strong>{sum_w:,} words</strong></div>'
                f'<div class="stat-pill green">🗜️ Reduced: <strong>{comp}%</strong></div>'
                f'<div class="stat-pill rose">⚙️ Mode: <strong>{mode_label}</strong></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Compression bar
            st.markdown(
                f'<div class="compression-bar-wrap">'
                f'<div class="compression-bar-label">'
                f'<span>Compression</span><span>{comp}%</span>'
                f'</div>'
                f'<div class="compression-bar-track">'
                f'<div class="compression-bar-fill" style="width:{comp}%"></div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            # Output card
            st.markdown(
                f'<div class="output-card">{summary}</div>',
                unsafe_allow_html=True,
            )

            # Copy expander
            with st.expander("📋  Copy plain text"):
                st.text_area("", value=summary, height=160, label_visibility="collapsed")

        else:
            st.error(f"❌ Summarization failed:\n\n```\n{summary}\n```")
            st.info(
                "💡 **Tips:**\n"
                "- Make sure your input has at least 3 sentences\n"
                "- For Abstractive mode, ensure you have an internet connection for first-time model download\n"
                "- Try switching to **Extractive** mode (no download needed)"
            )
