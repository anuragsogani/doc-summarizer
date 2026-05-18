"""
Interactive Streamlit dashboard for the Automated Document Summarizer.
Features high-end glassmorphic styling and dual-execution routing (FastAPI route
or local cached model fallback) to ensure robust standalone execution.
"""

import os
import time
import requests
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.pdf_extractor import extract_text_from_pdf
from src.chunker import HierarchicalSummarizer

# ----------------- Premium Page Configurations -----------------
st.set_page_config(
    page_title="Summarizer AI | High-Performance Document Synthesizer",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- Custom Premium CSS (Wow Theme) -----------------
st.markdown(
    """
    <style>
    /* Import modern Google font */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Global Background and Style */
    .stApp {
        background: radial-gradient(circle at top right, #1a1a2e, #16213e, #0f172a);
    }
    
    /* Glowing Title and Headers */
    .main-title {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0.2rem;
        text-shadow: 0px 10px 30px rgba(0, 242, 254, 0.15);
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.15rem;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
    }
    
    .metric-title {
        color: #94a3b8;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 4px;
    }
    
    .metric-value {
        color: #ffffff;
        font-size: 1.8rem;
        font-weight: 600;
    }
    
    /* Status Badge styling */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 15px;
    }
    
    .badge-api {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .badge-local {
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    </style>
    """,
    unsafe_allow_html=True
)

API_URL = "http://localhost:8000"

# ----------------- Check API Health -----------------
def check_api_health() -> bool:
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.status_code == 200:
            return response.json().get("status") == "ready"
    except:
        pass
    return False

# ----------------- Local Model Loader Fallback -----------------
@st.cache_resource
def load_local_summarizer() -> HierarchicalSummarizer:
    model_dir = "models/pytorch_summarizer"
    fallback_model = "sshleifer/distilbart-cnn-6-6"
    
    # Device detection
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
        
    if os.path.exists(model_dir):
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(fallback_model)
        model = AutoModelForSeq2SeqLM.from_pretrained(fallback_model)
        
    return HierarchicalSummarizer(model=model, tokenizer=tokenizer, device=device)

# Probe API status
api_online = check_api_health()

# ----------------- Streamlit UI Elements -----------------
st.markdown('<div class="main-title">💼 Summarizer AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">High-performance deep learning synthesis for massive multi-page PDF documents.</div>', unsafe_allow_html=True)

# Connection Status Badge
if api_online:
    st.markdown('<span class="badge badge-api">🟢 API ROUTING MODE (FastAPI Service Live)</span>', unsafe_allow_html=True)
else:
    st.markdown('<span class="badge badge-local">🟡 DIRECT LOCAL MODE (FastAPI Server Offline)</span>', unsafe_allow_html=True)

# Layout Setup
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📥 Input Document Source")
    
    # Input Selection Tab
    input_tab = st.radio("Choose source type:", ["Upload PDF File", "Raw Text Input"])
    
    source_text = ""
    uploaded_file = None
    
    if input_tab == "Upload PDF File":
        uploaded_file = st.file_uploader(
            "Drag & drop your multi-page PDF document:",
            type=["pdf"],
            help="Supports high-volume PDFs. Standard 50-page docs will be parsed and summarized hierarchically."
        )
        if uploaded_file:
            st.success(f"PDF Successfully Uploaded: {uploaded_file.name}")
            
    else:
        source_text = st.text_area(
            "Paste your target text here:",
            height=300,
            placeholder="Type or paste the contents of your text document..."
        )
        
    # Formatting Configuration Selection
    st.markdown("---")
    st.subheader("⚙️ Summary Layout Options")
    format_option = st.selectbox(
        "Choose target summary format layout:",
        ["Paragraph Cohesive", "Extract Key Takeaways (Bullets)", "Executive Structured Summary"]
    )
    
    # Map visual format option to query param string
    format_map = {
        "Paragraph Cohesive": "paragraph",
        "Extract Key Takeaways (Bullets)": "bullet_points",
        "Executive Structured Summary": "executive_summary"
    }
    format_type = format_map[format_option]
    
    generate_btn = st.button("🔥 Synthesize Document Summary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("💡 Synthesized Summary Output")
    
    if generate_btn:
        # 1. Validation check
        if input_tab == "Upload PDF File" and not uploaded_file:
            st.warning("Please upload a PDF document before running summarization.")
        elif input_tab == "Raw Text Input" and not source_text.strip():
            st.warning("Please paste target document text before running summarization.")
        else:
            with st.spinner("Synthesizing content hierarchically (MapReduce logic active)..."):
                start_time = time.perf_counter()
                summary_text = ""
                original_words = 0
                summary_words = 0
                elapsed_ms = 0.0
                
                # ------ MODE A: FastAPI Service Routing ------
                if api_online:
                    try:
                        if input_tab == "Upload PDF File":
                            # Reset stream and POST file
                            uploaded_file.seek(0)
                            files = {"file": (uploaded_file.name, uploaded_file.read(), "application/pdf")}
                            data = {"format_type": format_type}
                            response = requests.post(f"{API_URL}/summarize", files=files, data=data)
                        else:
                            data = {"text": source_text, "format_type": format_type}
                            response = requests.post(f"{API_URL}/summarize", data=data)
                            
                        if response.status_code == 200:
                            result = response.json()
                            summary_text = result["summary"]
                            original_words = result["original_word_count"]
                            summary_words = result["summary_word_count"]
                            elapsed_ms = result["processing_time_ms"]
                        else:
                            st.error(f"API Server Error ({response.status_code}): {response.text}")
                    except Exception as e:
                        st.error(f"HTTP Connection failed: {str(e)}")
                        
                # ------ MODE B: Local Fallback Routing ------
                if not summary_text:
                    if not api_online:
                        st.info("Initiating local inference fallback pipeline...")
                    try:
                        local_summarizer = load_local_summarizer()
                        
                        # Parse PDF locally if needed
                        if input_tab == "Upload PDF File":
                            os.makedirs("tmp", exist_ok=True)
                            temp_path = os.path.join("tmp", f"ui_{int(time.time())}_{uploaded_file.name}")
                            uploaded_file.seek(0)
                            with open(temp_path, "wb") as f:
                                f.write(uploaded_file.read())
                                
                            source_text = extract_text_from_pdf(temp_path)
                            if os.path.exists(temp_path):
                                os.remove(temp_path)
                                
                        original_words = len(source_text.split())
                        summary_text = local_summarizer.summarize(source_text, format_type=format_type)
                        summary_words = len(summary_text.split())
                        
                        end_time = time.perf_counter()
                        elapsed_ms = (end_time - start_time) * 1000.0
                    except Exception as le:
                        st.error(f"Local summarization processing failed: {str(le)}")
                        
                # Show results if summary was generated successfully
                if summary_text:
                    # Glassmorphic metrics layout
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.markdown(
                            f'<div style="text-align: center;"><div class="metric-title">Source Words</div>'
                            f'<div class="metric-value">{original_words}</div></div>',
                            unsafe_allow_html=True
                        )
                    with c2:
                        st.markdown(
                            f'<div style="text-align: center;"><div class="metric-title">Summary Words</div>'
                            f'<div class="metric-value">{summary_words}</div></div>',
                            unsafe_allow_html=True
                        )
                    with c3:
                        st.markdown(
                            f'<div style="text-align: center;"><div class="metric-title">Processing Time</div>'
                            f'<div class="metric-value">{elapsed_ms / 1000.0:.2f} s</div></div>',
                            unsafe_allow_html=True
                        )
                    st.markdown("---")
                    
                    # Display summary output
                    st.markdown(summary_text)
                    
                    # Download button
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.download_button(
                        label="📥 Download Structured Summary (.txt)",
                        data=summary_text,
                        file_name="synthesized_summary.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
    else:
        st.info("Input a document on the left and trigger the synthesis to view output here.")
        
    st.markdown('</div>', unsafe_allow_html=True)
