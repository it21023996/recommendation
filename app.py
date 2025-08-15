import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Paths ----------
MODEL_PATH = Path("models/word2vec_model.bin")
DATA_PATH  = Path("data/movies_df.pkl")  # change if your file name differs

# ---------- Loaders (cached) ----------
@st.cache_resource
def load_model(path: Path) -> Word2Vec:
    return Word2Vec.load(str(path))

@st.cache_data
def load_df(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".pkl":
        return pd.read_pickle(path)
    return pd.read_csv(path)

# ---------- Text utils ----------
def preprocess(text: str):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()

def build_vector(tokens, model: Word2Vec):
    vecs = [model.wv[w] for w in tokens if w in model.wv]
    if not vecs:
        return np.zeros(model.vector_size, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)

def ensure_vectors(df: pd.DataFrame, model: Word2Vec) -> pd.DataFrame:
    # Ensure 'tokens'
    if "tokens" not in df.columns:
        if "overview" not in df.columns:
            raise ValueError("DataFrame must contain an 'overview' column.")
        df = df.copy()
        df["tokens"] = df["overview"].fillna("").apply(preprocess)

    # Ensure 'vector'
    if "vector" not in df.columns or df["vector"].isna().any():
        df = df.copy()
        df["vector"] = df["tokens"].apply(lambda t: build_vector(t, model))
    return df

def recommend_by_text(query: str, df: pd.DataFrame, model: Word2Vec, top_n: int = 10):
    tokens = preprocess(query)
    qvec = build_vector(tokens, model).reshape(1, -1)

    movie_matrix = np.vstack(df["vector"].values)
    sims = cosine_similarity(qvec, movie_matrix).flatten()

    top_idx = sims.argsort()[::-1][:top_n]
    results = df.iloc[top_idx][["title", "overview"]].copy()
    results.insert(0, "score", sims[top_idx].round(4))
    return results

# ---------- App ----------
st.set_page_config(page_title="Movie Recommender (Word2Vec)", page_icon="🎬")
st.title("🎬 Movie Recommendation App (Word2Vec)")
st.caption("Type any description or keywords and get similar movies based on overview semantics.")

# Load assets
if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Model/Data files not found. Check paths in app.py.")
    st.stop()

model = load_model(MODEL_PATH)
df = load_df(DATA_PATH)

# Prepare tokens + vectors if missing
try:
    df = ensure_vectors(df, model)
except Exception as e:
    st.error(f"Error preparing DataFrame: {e}")
    st.stop()

# UI
query = st.text_input("Enter a description or keywords (e.g., 'alone life', 'wrongfully imprisoned'):")
top_n = st.slider("How many results?", 5, 20, 10)

if st.button("Recommend"):
    if not query.strip():
        st.warning("Please type something first.")
    else:
        recs = recommend_by_text(query, df, model, top_n)
        st.subheader("Top recommendations")
        st.dataframe(recs, use_container_width=True)

st.sidebar.header("Files")
st.sidebar.write(f"Model: `{MODEL_PATH}`")
st.sidebar.write(f"Data: `{DATA_PATH}`")
st.sidebar.write(f"Movies loaded: **{len(df)}**")
