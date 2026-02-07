# =========================
# Intent logic
# =========================

INTENT_MAP = {
    "dismiss": "Reason for dismissal",
    "termination": "Reason for dismissal",
    "fired": "Reason for dismissal",
    "why": "Reason for dismissal",
    "decision": "Final outcome",
    "judgment": "Final outcome"
}

QUERY_TEMPLATES = {
    "Reason for dismissal": "reason for dismissal and misconduct",
    "Final outcome": "final judgment and court decision",
    "General legal reasoning": "summary of the legal reasoning in the case"
}


def resolve_intent(user_query: str) -> str:
    q = user_query.lower()
    for key, intent in INTENT_MAP.items():
        if key in q:
            return intent
    return "General legal reasoning"


# =========================
# Load retrieval assets
# =========================

import faiss
import pickle
import numpy as np
import os
from sentence_transformers import SentenceTransformer

# Get absolute path of the directory containing this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Helper to resolve asset paths
def get_asset_path(filename):
    return os.path.join(BASE_DIR, filename)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index(get_asset_path("faiss_index.bin"))

with open(get_asset_path("chunks.pkl"), "rb") as f:
    chunks = pickle.load(f)

with open(get_asset_path("chunk_metadata.pkl"), "rb") as f:
    chunk_metadata = pickle.load(f)

# 🔑 IMPORTANT: embeddings must be stored
with open(get_asset_path("embeddings.pkl"), "rb") as f:
    embeddings = pickle.load(f)


def retrieve_context(query, case_file=None, k=5):
    query_embedding = embedding_model.encode([query], convert_to_numpy=True)

    if case_file:
        valid_indices = [
            i for i, m in enumerate(chunk_metadata)
            if m["file"] == case_file
        ]

        if not valid_indices:
            return [], []

        sub_embeddings = embeddings[valid_indices]

        sub_index = faiss.IndexFlatL2(sub_embeddings.shape[1])
        sub_index.add(sub_embeddings)

        _, I = sub_index.search(query_embedding, k)
        indices = [valid_indices[i] for i in I[0]]
    else:
        _, I = index.search(query_embedding, k)
        indices = I[0]

    return (
        [chunks[i] for i in indices],
        [chunk_metadata[i] for i in indices]
    )


# =========================
# Prompt
# =========================

def build_prompt(query, retrieved_chunks):
    context = "\n\n".join(retrieved_chunks)

    return f"""
You are a legal research assistant.

Answer ONLY using the context below.
If the answer is not present, say "Not found in provided context."

Context:
{context}

Question:
{query}

Answer:
"""


# =========================
# Generation (SAFE MODE)
# =========================

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32  # ✅ CPU safe
)

tokenizer.pad_token = tokenizer.eos_token


def generate_answer(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=150
        )

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)

    # 🔑 Strip prompt
    return decoded.split("Answer:")[-1].strip()


# =========================
# Orchestrator
# =========================

def handle_user_query(user_query, case_file=None):
    intent = resolve_intent(user_query)
    structured_query = QUERY_TEMPLATES[intent]

    retrieved_chunks, retrieved_sources = retrieve_context(
        structured_query,
        case_file
    )

    prompt = build_prompt(structured_query, retrieved_chunks)

    answer = generate_answer(prompt)

    return {
        "interpreted_intent": intent,
        "answer": answer,
        "evidence": retrieved_sources
    }
