import math
import numpy as np
import torch
import torch.nn.functional as F
eps = 1e-8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"*** device is initially [{device}]")

device = "cpu"
print(f"Resetting the device to [{device}] for numpy compatibility")

# 1. Toy Domain Setup: Support Departments & Incoming Tickets
FAQ_CATEGORIES: dict[str, str] = {
    "BILLING": "payment card declined invoice refund charge",
    "AUTH": "password reset login locked account two factor",
    "SHIPPING": "package delayed tracking number delivery lost box",
}

INCOMING_TICKETS: list[str] = [
    "my credit card charge failed",
    "forgot my login password cannot access account",
    "where is my delivery tracking says delayed",
]


class MiniEmbedder:
    def __init__(self, vocab: list[str], d_model: int = 16) -> None:
        self.d_model = d_model
        self.word_to_id = {word: idx for idx, word in enumerate(vocab)}
        # Seeded random embeddings simulating pre-trained semantic clusters
        rng = np.random.default_rng(seed=42)
        self.embedding_table = rng.normal(0, 0.1, size=(len(vocab), d_model))

        # Inject synthetic semantic similarity for our toy test
        self._inject_toy_semantics()

        self.base = 10000.0

    def _inject_toy_semantics(self) -> None:
        """Nudges related words closer in vector space to simulate pre-training."""
        clusters = [
            ["payment", "card", "credit", "charge", "invoice", "refund", "declined", "failed"],
            ["password", "reset", "login", "locked", "account", "access", "forgot"],
            ["package", "delayed", "tracking", "delivery", "lost", "box"],
        ]
        rng = np.random.default_rng(seed=99)
        for cluster in clusters:
            base_vec = rng.normal(0, 1.0, size=(self.d_model,))
            for word in cluster:
                if word in self.word_to_id:
                    idx = self.word_to_id[word]
                    self.embedding_table[idx] = base_vec + rng.normal(0, 0.15, size=(self.d_model,))

    def tokenize(self, text: str) -> list[int]:
        return [self.word_to_id[w] for w in text.lower().split() if w in self.word_to_id]

    def get_positional_encoding(self, seq_len: int) -> np.ndarray:
        """
        TODO 1: Implement sinusoidal positional encoding.
        Returns a matrix of shape (seq_len, self.d_model).
        """
        # pe = np.zeros((seq_len, self.d_model))
        # Your code here
        dtype = np.float32

        pe = np.zeros((seq_len, self.d_model), device=device, dtype=dtype)
        pos = np.arange(seq_len, device=device, dtype=dtype)[:, np.newaxis]
               # ( .unsqueeze(1))  # (seq_len, 1)
        two_i = np.arange(0, self.d_model, 2, device=device, dtype=dtype)  # (d_model // 2,)
        div_term = np.exp(-two_i * (math.log(self.base) / self.d_model))

        pe[:, 0::2] = np.sin(pos * div_term)
        pe[:, 1::2] = np.cos(pos * div_term)

        return pe

    def encode_sentence(self, text: str) -> np.ndarray:
        """Converts text -> token IDs -> embeddings + positional encoding -> mean pooled vector."""
        token_ids = self.tokenize(text)
        if not token_ids:
            return np.zeros(self.d_model)
        token_vecs = self.embedding_table[token_ids]  # Shape: (seq_len, d_model)
        pos_vecs = self.get_positional_encoding(len(token_ids))
        combined = token_vecs + pos_vecs
        # Mean pooling collapses (seq_len, d_model) -> (d_model,) for sentence comparison
        return np.mean(combined, axis=0)


def cosine_similarity(A: np.ndarray, B: np.ndarray) -> float:
    """
    TODO 2: Compute cosine similarity between two 1D vectors: (A . B) / (||A|| * ||B||)
    """
    # Your code here

    # A and B are 1D tensors of shape (d,)
    # sim = F.cosine_similarity(A, B, dim=0)

    dot_product = np.dot(A, B)
    norm_product = np.linalg.norm(A) * np.linalg.norm(B)

    sim = dot_product / np.maximum(norm_product, eps)
    return sim


def main() -> None:
    # Build vocabulary from categories + tickets
    all_words = set(" ".join(list(FAQ_CATEGORIES.values()) + INCOMING_TICKETS).lower().split())
    embedder = MiniEmbedder(vocab=sorted(all_words), d_model=16)

    category_vecs = {cat: embedder.encode_sentence(desc) for cat, desc in FAQ_CATEGORIES.items()}

    for ticket in INCOMING_TICKETS:
        ticket_vec = embedder.encode_sentence(ticket)
        scores = {cat: cosine_similarity(ticket_vec, c_vec) for cat, c_vec in category_vecs.items()}
        best_match = max(scores, key=scores.get)
        print(f"Ticket: '{ticket}'\n  -> Routed to: {best_match} | Scores: {scores}\n")


if __name__ == "__main__":
    main()
