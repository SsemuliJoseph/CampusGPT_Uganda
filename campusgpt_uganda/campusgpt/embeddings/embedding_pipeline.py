"""
embeddings/embedding_pipeline.py
==================================
CONCEPT 13: Embeddings — Turning Text into Vectors

WHAT ARE VECTOR EMBEDDINGS?
═══════════════════════════════════════════════════════════════════════════
An embedding is a dense vector (list of floats) that captures the semantic
meaning of text. It's how computers understand language mathematically.

Text:  "Computer Science fees at MUST"
       ↓  (embedding model)
Vector: [0.23, -0.11, 0.87, 0.04, -0.56, ..., 0.19]  ← 768 numbers

The key property: similar meanings → similar vectors.

VISUALISATION (simplified to 2D — real embeddings are 768-1024D):
    
    "tuition fees"        ●  ← close together
    "payment amount"      ●
    
    "graduation ceremony" ●  ← far from fees, close to each other
    "degree conferment"   ●
    
    "football match"         ● ← far from everything above

This mathematical property makes semantic search possible.

THREE EMBEDDING MODELS COVERED:
═══════════════════════════════════════════════════════════════════════════
1. BGE (BAAI General Embedding) — best general-purpose
2. Qwen Embedding — great for multilingual (useful for Luganda!)
3. MiniLM — fastest, smallest, good for prototyping

EMBEDDING FINE-TUNING (Advanced):
═══════════════════════════════════════════════════════════════════════════
Unsloth now supports embedding model fine-tuning (1.8–3.3× faster).
This is useful when:
- Your domain uses unusual terminology
- General embeddings perform poorly on your retrieval task
- You want "Computer Science fees" to be extremely close to "CS tuition"
  even if the general model doesn't know your university's terminology.
"""

import json
import numpy as np
from pathlib import Path
from typing import Union

try:
    from sentence_transformers import SentenceTransformer, util
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False
    print("⚠️  Run: pip install sentence-transformers")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

EMBEDDING_MODELS = {

    "bge-small": {
        "name": "BAAI/bge-small-en-v1.5",
        "dimension": 384,
        "size_mb": 130,
        "language": "English only",
        "speed": "Very fast",
        "quality": "Good",
        "best_for": "Fast prototyping, CPU deployment",
        "use_instruction": False,
    },

    "bge-base": {
        "name": "BAAI/bge-base-en-v1.5",
        "dimension": 768,
        "size_mb": 440,
        "language": "English only",
        "speed": "Fast",
        "quality": "Very good",
        "best_for": "Balanced quality/speed for English",
        "use_instruction": False,
    },

    "bge-m3": {
        "name": "BAAI/bge-m3",
        "dimension": 1024,
        "size_mb": 2300,
        "language": "100+ languages including Luganda",
        "speed": "Moderate",
        "quality": "Excellent",
        "best_for": "Multilingual retrieval — BEST FOR CAMPUSGPT UGANDA",
        "use_instruction": False,
        "notes": "Supports Luganda text, ideal for Uganda context",
    },

    "qwen-embedding": {
        "name": "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
        "dimension": 1536,
        "size_mb": 3000,
        "language": "Multilingual",
        "speed": "Slow (large model)",
        "quality": "State-of-the-art",
        "best_for": "Highest quality retrieval when compute is available",
        "use_instruction": True,
    },

    "minilm": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "dimension": 384,
        "size_mb": 90,
        "language": "English primarily",
        "speed": "Fastest",
        "quality": "Good",
        "best_for": "Quick demos, memory-constrained environments",
        "use_instruction": False,
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# EMBEDDING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class EmbeddingPipeline:
    """
    Unified interface for generating embeddings with different models.

    CONCEPT: Why a unified interface?
        Different embedding models have slightly different APIs.
        (BGE uses a query instruction prefix, Qwen needs chat-style input, etc.)
        This class hides those differences — you just call .embed() on any text.
    """

    def __init__(self, model_key: str = "bge-small"):
        if not ST_AVAILABLE:
            raise ImportError("pip install sentence-transformers")

        config = EMBEDDING_MODELS.get(model_key)
        if not config:
            raise ValueError(f"Unknown model key. Choose from: {list(EMBEDDING_MODELS.keys())}")

        self.config = config
        self.model_name = config["name"]
        self.dimension = config["dimension"]
        self.use_instruction = config.get("use_instruction", False)

        print(f"📥 Loading embedding model: {self.model_name}")
        print(f"   Dimension: {self.dimension}")
        print(f"   Language: {config['language']}")
        self.model = SentenceTransformer(self.model_name)
        print(f"✅ Embedding model loaded")

    def embed_documents(self, texts: list, batch_size: int = 64) -> np.ndarray:
        """
        Embeds a list of documents (passages to store in the knowledge base).

        CONCEPT: Document vs Query embeddings
            Some models (like BGE) use different instructions for documents vs queries.
            Documents: "Represent this sentence for searching relevant passages: {text}"
            Queries:   "Represent this question for retrieving passages: {question}"

            This asymmetry improves retrieval because documents and queries
            have different linguistic patterns.
        """
        if self.use_instruction:
            # Qwen-style: use instruction prefix for documents
            instruction = "Represent this document for retrieval: "
            texts = [instruction + t for t in texts]

        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
        )

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embeds a single query (user question).

        Note: Uses query-specific instruction for models that support it.
        """
        if self.use_instruction:
            query = "Represent this question for retrieval: " + query

        return self.model.encode(
            query,
            normalize_embeddings=True,
        )

    def similarity(self, text_a: str, text_b: str) -> float:
        """
        Computes cosine similarity between two texts.
        Returns value between 0 (different) and 1 (identical meaning).
        """
        emb_a = self.embed_query(text_a)
        emb_b = self.embed_query(text_b)
        return float(util.cos_sim(emb_a, emb_b)[0][0])

    def find_most_similar(self, query: str, candidates: list, top_k: int = 3) -> list:
        """
        Finds the most semantically similar texts from a list of candidates.

        Args:
            query:      The search query
            candidates: List of text strings to search through
            top_k:      How many results to return

        Returns:
            List of (text, similarity_score) tuples, sorted by score
        """
        query_emb = self.embed_query(query)
        candidate_embs = self.embed_documents(candidates)

        # Compute cosine similarity between query and all candidates
        scores = util.cos_sim(query_emb, candidate_embs)[0]

        # Get top-k indices
        top_indices = scores.argsort(descending=True)[:top_k]

        return [
            (candidates[i], round(float(scores[i]), 4))
            for i in top_indices
        ]


# ══════════════════════════════════════════════════════════════════════════════
# DEMONSTRATION: SEMANTIC SEARCH ON UNIVERSITY QA
# ══════════════════════════════════════════════════════════════════════════════

def demo_semantic_search():
    """
    Demonstrates semantic search on a small university knowledge base.

    Shows the key advantage over keyword search:
    - "tuition costs" finds "fees" passages (synonyms)
    - "entry requirements" finds "admission criteria" passages
    - "exam rules" finds "examination conduct" passages
    """
    if not ST_AVAILABLE:
        print("Install: pip install sentence-transformers")
        return

    print("🔍 Semantic Search Demo")
    print("=" * 50)

    # Small university knowledge base
    knowledge_base = [
        "Computer Science fees at MUST are UGX 1,800,000 to 2,200,000 per semester for private sponsorship.",
        "The minimum attendance requirement is 75% for all lectures. Below this, students are barred from exams.",
        "Admission to Computer Science requires UACE with 2 principal passes including Mathematics.",
        "The hostel curfew is 10 PM for female students and 11 PM for male students on weekdays.",
        "Graduation requires a minimum Cumulative GPA of 2.0 and completion of the Final Year Project.",
        "Students can defer studies for medical reasons, financial hardship, or pregnancy with formal approval.",
        "The maximum retake attempts for any single course is 3. Failing a core course 3 times leads to discontinuation.",
        "First Class Honours is awarded for a Cumulative GPA of 4.4 to 5.0.",
    ]

    # Queries — note these use DIFFERENT WORDS than the knowledge base
    # This demonstrates semantic (meaning-based) vs keyword search
    test_queries = [
        "How much does university cost?",          # → fees passage
        "Can I miss some lectures?",               # → attendance passage
        "What grades do I need to get in?",        # → admission passage
        "When must I be back in the hostel?",      # → curfew passage
        "What do I need to do to get my degree?",  # → graduation passage
    ]

    # Load a fast model for the demo
    pipeline = EmbeddingPipeline("minilm")

    # Pre-embed all knowledge base passages
    print("\n📚 Pre-computing knowledge base embeddings...")
    kb_embeddings = pipeline.embed_documents(knowledge_base)

    print("\n🔍 Running semantic search queries:")
    print("-" * 50)

    for query in test_queries:
        results = pipeline.find_most_similar(query, knowledge_base, top_k=1)
        best_match, score = results[0]
        print(f"\nQuery:  '{query}'")
        print(f"Match:  '{best_match[:80]}...'")
        print(f"Score:  {score:.3f} ({'strong' if score > 0.7 else 'moderate' if score > 0.5 else 'weak'} match)")


# ══════════════════════════════════════════════════════════════════════════════
# ADVANCED: EMBEDDING FINE-TUNING WITH UNSLOTH
# ══════════════════════════════════════════════════════════════════════════════

def demo_embedding_finetuning_concept():
    """
    Explains embedding fine-tuning with Unsloth.

    NOTE: Actual embedding fine-tuning requires a GPU and larger dataset.
    This function explains the concept and shows the code structure.

    Unsloth embedding fine-tuning: 1.8–3.3× faster than standard training.
    Requires ~3GB VRAM for small models.

    When to fine-tune embeddings:
        - General embedding models don't know your domain's terminology
        - "PUJAB" (Uganda-specific admissions board) → not in general vocabulary
        - "UACE" vs "A-Level" → should map to same vector
        - "guild fee" (Ugandan term) → should relate to "student union fee"
    """
    print("📖 Embedding Fine-Tuning Concept")
    print("=" * 50)
    print("""
Embedding fine-tuning teaches the model that Uganda-specific terms
are semantically related to their general equivalents.

TRAINING DATA FORMAT (contrastive pairs):
─────────────────────────────────────────
Positive pairs (should be close in vector space):
  "PUJAB application" ↔ "university admissions process"
  "UACE results"      ↔ "A-Level exam grades"
  "guild levy"        ↔ "student union fee"
  "industrial training" ↔ "work internship"

Negative pairs (should be far apart):
  "Computer Science fees" ↔ "football match schedule"
  "graduation ceremony"   ↔ "hostel meal times"

TRAINING OBJECTIVE (InfoNCE / Contrastive Loss):
  Minimise distance between positive pairs
  Maximise distance between negative pairs

UNSLOTH EMBEDDING FINE-TUNING CODE:
──────────────────────────────────────
# pip install unsloth
from unsloth import FastEmbeddingModel

model = FastEmbeddingModel.from_pretrained(
    "BAAI/bge-small-en-v1.5",
    load_in_4bit=True,   # Memory efficient
)

# Your training pairs
train_dataset = [
    {"anchor": "UACE results", "positive": "A-Level exam grades", "negative": "football results"},
    {"anchor": "PUJAB", "positive": "university admissions board", "negative": "cooking recipe"},
    # ... hundreds more pairs
]

# Train with MatryoshkaLoss for flexible vector dimensions
from sentence_transformers import SentenceTransformerTrainer
from sentence_transformers.losses import MatryoshkaLoss, MultipleNegativesRankingLoss

inner_loss = MultipleNegativesRankingLoss(model)
train_loss = MatryoshkaLoss(model, inner_loss, matryoshka_dims=[384, 256, 128, 64])

trainer = SentenceTransformerTrainer(model=model, train_dataset=train_dataset, loss=train_loss)
trainer.train()

This runs 1.8-3.3× faster with Unsloth than standard training!
See: reddit.com/r/LocalLLaMA/comments/1qk9vmv
    """)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def compare_embedding_models():
    """Prints a comparison table of available embedding models."""
    print("\n📊 Embedding Model Comparison")
    print("=" * 80)
    print(f"{'Model':<20} {'Dim':>5} {'Size':>8} {'Language':<15} {'Quality':<12} {'Speed':<10}")
    print("-" * 80)
    for key, cfg in EMBEDDING_MODELS.items():
        print(
            f"{key:<20} {cfg['dimension']:>5} {str(cfg['size_mb'])+'MB':>8} "
            f"{cfg['language'][:15]:<15} {cfg['quality']:<12} {cfg['speed']:<10}"
        )
    print("\n💡 For CampusGPT Uganda: Use bge-m3 (multilingual) for production")
    print("   Use minilm for fast testing and prototyping")


if __name__ == "__main__":
    compare_embedding_models()
    print()
    demo_semantic_search()
    print()
    demo_embedding_finetuning_concept()
