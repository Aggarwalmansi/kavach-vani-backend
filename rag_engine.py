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

import faiss
import pickle
import numpy as np
import os
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Get absolute path of the directory containing this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Helper to resolve asset paths
def get_asset_path(filename):
    return os.path.join(BASE_DIR, filename)

class RagEngine:
    _instance = None

    def __init__(self):
        self.embedding_model = None
        self.index = None
        self.chunks = None
        self.chunk_metadata = None
        self.embeddings = None
        self.groq_client = None
        self.initialized = False

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def initialize(self):
        if self.initialized:
            return

        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

        print("Loading FAISS index...")
        self.index = faiss.read_index(get_asset_path("faiss_index.bin"))

        print("Loading chunks...")
        with open(get_asset_path("chunks.pkl"), "rb") as f:
            self.chunks = pickle.load(f)

        with open(get_asset_path("chunk_metadata.pkl"), "rb") as f:
            self.chunk_metadata = pickle.load(f)

        print("Loading embeddings...")
        with open(get_asset_path("embeddings.pkl"), "rb") as f:
            self.embeddings = pickle.load(f)

        print("Initializing Groq Client...")
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        self.groq_client = Groq(api_key=api_key)
        
        self.initialized = True

    def resolve_intent(self, user_query: str) -> str:
        q = user_query.lower()
        for key, intent in INTENT_MAP.items():
            if key in q:
                return intent
        return "General legal reasoning"

    def retrieve_context(self, query, case_file=None, k=5):
        self.initialize()
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)

        if case_file:
            valid_indices = [
                i for i, m in enumerate(self.chunk_metadata)
                if m["file"] == case_file
            ]

            if not valid_indices:
                return [], []

            sub_embeddings = self.embeddings[valid_indices]

            sub_index = faiss.IndexFlatL2(sub_embeddings.shape[1])
            sub_index.add(sub_embeddings)

            _, I = sub_index.search(query_embedding, k)
            indices = [valid_indices[i] for i in I[0]]
        else:
            _, I = self.index.search(query_embedding, k)
            indices = I[0]

        return (
            [self.chunks[i] for i in indices],
            [self.chunk_metadata[i] for i in indices]
        )

    def build_prompt(self, query, retrieved_chunks):
        context = "\n\n".join(retrieved_chunks)
        # Return a structured content string, but generation method will handle system/user role
        return f"""
Context:
{context}

Question:
{query}
"""

    def generate_answer(self, prompt):
        self.initialize()
        
        # System instruction for strict context adherence
        system_instruction = (
            "You are a legal research assistant. "
            "Answer ONLY using the provided context. "
            "If the answer is not present in the context, say 'Not found in provided context.' "
            "Do not use outside knowledge."
        )

        try:
            chat_completion = self.groq_client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": system_instruction
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model="llama-3.3-70b-versatile",
                temperature=0.0, # Deterministic
                max_tokens=300,
                timeout=10.0 # 10s timeout
            )
            return chat_completion.choices[0].message.content.strip()
        except Exception as e:
            print(f"Groq API Error: {e}")
            if "401" in str(e):
                return "Error: Invalid API Key. Please check your GROQ_API_KEY."
            if "404" in str(e) or "model" in str(e).lower():
                 return "Error: Model not found or decommissioned. Check model name."
            return "Error generating answer. Please try again later."

    def handle_user_query(self, user_query, case_file=None):
        self.initialize()
        intent = self.resolve_intent(user_query)
        structured_query = QUERY_TEMPLATES[intent]

        retrieved_chunks, retrieved_sources = self.retrieve_context(
            structured_query,
            case_file
        )

        prompt = self.build_prompt(structured_query, retrieved_chunks)
        answer = self.generate_answer(prompt)

        return {
            "interpreted_intent": intent,
            "answer": answer,
            "evidence": retrieved_sources
        }

# Global entry point for backward compatibility / easy import
def handle_user_query(user_query, case_file=None):
    engine = RagEngine.get_instance()
    return engine.handle_user_query(user_query, case_file)
