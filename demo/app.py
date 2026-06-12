"""
Live demo: Ukrainian e-commerce RAG — raw vs compressed.
User types a query, sees token counts, costs, and responses side by side.

Run: streamlit run demo/app.py
"""

import os
import sys
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import numpy as np
import pandas as pd
import tiktoken
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "03_ecommerce_rag", "data")

# ── Page config ──
st.set_page_config(
    page_title="Cyrillic Token Overhead — Live Demo",
    page_icon="🔤",
    layout="wide",
)

st.title("Two Bytes per Letter")
st.markdown("**How much more does Ukrainian e-commerce AI cost — and how compression fixes it**")
st.markdown("---")


# ── Load models (cached) ──
@st.cache_resource
def load_models():
    kb = pd.read_parquet(os.path.join(DATA_DIR, "knowledge_base.parquet"))
    emb_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    kb_emb = emb_model.encode(kb["text"].tolist(), show_progress_bar=False)
    tok = tiktoken.get_encoding("o200k_base")

    compressor = None
    try:
        from llmlingua import PromptCompressor
        compressor = PromptCompressor(
            model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
            use_llmlingua2=True, device_map="cpu",
        )
    except Exception:
        pass

    return kb, emb_model, kb_emb, tok, compressor


kb, emb_model, kb_emb, tok, compressor = load_models()

# ── Sidebar ──
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Products to retrieve", 3, 15, 5)
    comp_rate = st.slider("Compression rate", 0.3, 0.8, 0.5, 0.05)
    price_per_m = st.number_input("Price per 1M input tokens ($)", value=2.50, step=0.10)
    monthly_queries = st.number_input("Monthly queries", value=1_000_000, step=100_000)

    st.markdown("---")
    st.markdown(f"**KB:** {len(kb):,} products, {len(kb['category'].unique())} categories")
    st.markdown(f"**Compressor:** {'LLMLingua-2' if compressor else 'Not loaded'}")

# ── Sample queries ──
samples = [
    "Скільки коштує Dyson V15?",
    "Порівняй Samsung та LG холодильники",
    "Найкращі навушники до 5000 грн",
    "Який пилосос купити для квартири з тваринами?",
    "Топ-3 ноутбуки для роботи",
]

st.markdown("**Try a query:**")
col_samples = st.columns(len(samples))
for i, sample in enumerate(samples):
    if col_samples[i].button(sample[:20] + "…", key=f"sample_{i}"):
        st.session_state["query"] = sample

query = st.text_input(
    "Or type your own (Ukrainian):",
    value=st.session_state.get("query", ""),
    placeholder="Наприклад: скільки коштує iPhone 16 Pro?",
)

if not query:
    st.info("Type a query above or click a sample to start.")
    st.stop()

# ── Retrieve ──
q_emb = emb_model.encode([query])
scores = cosine_similarity(q_emb, kb_emb)[0]
top_idx = np.argsort(scores)[-top_k:][::-1]
retrieved = kb.iloc[top_idx]

context = "\n\n".join(f"[Товар {i+1}]\n{row['text']}" for i, (_, row) in enumerate(retrieved.iterrows()))
prompt_raw = f"{context}\n\nЗапитання: {query}\n\nВідповідай українською."

# ── Compress ──
if compressor:
    t0 = time.time()
    comp_result = compressor.compress_prompt(context=[context], rate=comp_rate)
    comp_time = time.time() - t0
    compressed = comp_result["compressed_prompt"]
    prompt_comp = f"{compressed}\n\nЗапитання: {query}\n\nВідповідай українською."
else:
    compressed = context
    prompt_comp = prompt_raw
    comp_time = 0

# ── Token counts ──
raw_tokens = len(tok.encode_ordinary(prompt_raw))
comp_tokens = len(tok.encode_ordinary(prompt_comp))
saving_pct = (1 - comp_tokens / raw_tokens) * 100 if raw_tokens > 0 else 0

# ── Display ──
st.markdown("---")

# Metrics row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Raw tokens", f"{raw_tokens:,}")
col2.metric("Compressed tokens", f"{comp_tokens:,}", delta=f"-{saving_pct:.0f}%", delta_color="inverse")
col3.metric("Monthly cost (raw)", f"${raw_tokens * monthly_queries * price_per_m / 1e6:,.0f}")
col4.metric("Monthly cost (compressed)", f"${comp_tokens * monthly_queries * price_per_m / 1e6:,.0f}",
            delta=f"-${(raw_tokens - comp_tokens) * monthly_queries * price_per_m / 1e6:,.0f}", delta_color="inverse")

st.markdown("---")

# Side by side
left, right = st.columns(2)

with left:
    st.subheader(f"Raw context ({raw_tokens:,} tokens)")
    st.text_area("", prompt_raw, height=400, key="raw", disabled=True)

with right:
    st.subheader(f"Compressed ({comp_tokens:,} tokens, {comp_time:.1f}s)")
    st.text_area("", prompt_comp, height=400, key="comp", disabled=True)

# ── Retrieved products table ──
st.markdown("---")
st.subheader("Retrieved products")
display_df = retrieved[["title", "price", "brand", "rating", "reviews", "category"]].copy()
display_df.columns = ["Product", "Price (₴)", "Brand", "Rating", "Reviews", "Category"]
st.dataframe(display_df, use_container_width=True, hide_index=True)

# ── Footer ──
st.markdown("---")
st.caption(
    f"Data: {len(kb):,} Rozetka products via API | "
    f"Tokenizer: o200k (GPT-5.4) | "
    f"Compressor: LLMLingua-2 (XLM-RoBERTa) | "
    f"Retriever: paraphrase-multilingual-MiniLM-L12-v2"
)
