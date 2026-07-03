"""
rag/rag_pipeline.py
====================
PHASE 3: RAG — Retrieval-Augmented Generation

CONCEPT: WHY RAG?
═══════════════════════════════════════════════════════════════════════════
Problem: Even a fine-tuned LLM has limitations:
  1. Knowledge cutoff — can't know about changes made after training
  2. Hallucination — confidently makes up facts
  3. Context size — can't memorise every document in its weights

Solution: RAG
  Instead of STORING knowledge in weights, we RETRIEVE it at query time.
  The LLM becomes a smart reader/reasoner, not a fact memoriser.

THE RAG PIPELINE:
═══════════════════════════════════════════════════════════════════════════

  User Query
      │
      ▼
  [RETRIEVAL STAGE]
  Query → Embedding Model → Query Vector
      │
      ▼
  ChromaDB Vector Store ← (built from your university PDFs)
      │  "Find the 3 most similar document chunks"
      ▼
  Top-K Relevant Passages (e.g., 3 chunks about fees)
      │
      ▼
  [GENERATION STAGE]
  Prompt = System + Retrieved Passages + User Question
      │
      ▼
  LLM generates answer GROUNDED IN the retrieved passages
      │
      ▼
  Response + Source Citations

CONCEPT: VECTOR EMBEDDINGS
═══════════════════════════════════════════════════════════════════════════
Text → Embedding Model → Vector (list of 768 or 1024 floats)

"Admission requirements" → [0.23, -0.11, 0.45, ..., 0.09]
"Entry qualifications"   → [0.21, -0.13, 0.44, ..., 0.07]  ← similar!
"Weather in Kampala"     → [-0.55, 0.88, -0.12, ..., 0.33] ← different!

Semantically similar text produces similar vectors.
We can find relevant documents by finding vectors close to the query vector.
This is SEMANTIC SEARCH (not keyword search).

CONCEPT: SIMILARITY SEARCH
═══════════════════════════════════════════════════════════════════════════
How do we measure if two vectors are "similar"?
  Cosine Similarity: measures the angle between two vectors
    cos(θ) = 1.0 → identical direction → same meaning
    cos(θ) = 0.0 → perpendicular → unrelated
    cos(θ) = -1.0 → opposite direction → opposite meaning

ChromaDB uses cosine similarity by default.
"""

import json
from pathlib import Path
from typing import Optional

# ─── Embedding models ─────────────────────────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False
    print("⚠️  sentence-transformers not installed: pip install sentence-transformers")

# ─── Vector store ─────────────────────────────────────────────────────────────
try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    print("⚠️  chromadb not installed: pip install chromadb")

# ─── PDF loading ──────────────────────────────────────────────────────────────
try:
    from pypdf import PdfReader
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# ─── LLM inference ────────────────────────────────────────────────────────────
try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

# CONCEPT: Embedding Model Selection
# ──────────────────────────────────────────────────────────────────────────────
# Different embedding models have different strengths:
#
# BGE-M3 (BAAI/bge-m3):
#   - State-of-the-art multilingual embedding model
#   - Supports 100+ languages including Luganda (useful for Ugandan context!)
#   - 1024-dimensional vectors
#   - Best overall quality
#   - Size: ~2.3 GB
#
# BGE-Small (BAAI/bge-small-en-v1.5):
#   - Small, fast, English-only
#   - 384-dimensional vectors
#   - Good for constrained environments
#   - Size: ~130 MB
#
# all-MiniLM-L6-v2 (sentence-transformers):
#   - Very fast, small
#   - Great for prototyping
#   - Size: ~90 MB
#
# For CampusGPT Uganda: BGE-M3 is best (multilingual + high quality)
# For testing/development: all-MiniLM-L6-v2 (fastest download)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # Fast for demo; upgrade to bge-m3 for production
CHROMA_DB_PATH = "data/chroma_db"
COLLECTION_NAME = "campusgpt_knowledge_base"

# CONCEPT: Chunk size for RAG
# Each document chunk should be:
# - Large enough to contain complete information (avoid cutting mid-sentence)
# - Small enough to stay within context window
# - 300-500 words is the RAG sweet spot
CHUNK_SIZE = 400  # words per chunk
CHUNK_OVERLAP = 50  # word overlap between chunks

# How many chunks to retrieve for each query
TOP_K = 3


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: DOCUMENT LOADING AND CHUNKING
# ══════════════════════════════════════════════════════════════════════════════

class DocumentLoader:
    """
    Loads university documents (PDFs or text) and splits them into chunks.

    CONCEPT — Why chunking for RAG?
        We can't embed an entire 200-page document as one vector.
        A single vector would average all the information and lose specifics.
        Instead, we embed each passage separately.
        This way, "fees for Computer Science" retrieves only the fees section,
        not the entire prospectus.
    """

    def load_pdf(self, pdf_path: str) -> list:
        """Loads a PDF and returns list of (text, metadata) tuples."""
        if not PDF_AVAILABLE:
            raise ImportError("Run: pip install pypdf")

        reader = PdfReader(pdf_path)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and len(text.strip()) > 100:
                pages.append({
                    "text": text.strip(),
                    "source": pdf_path,
                    "page": i + 1,
                })
        return pages

    def load_text_file(self, txt_path: str) -> list:
        """Loads a plain text file."""
        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read()
        return [{"text": text, "source": txt_path, "page": 1}]

    def load_dataset_as_documents(self, jsonl_path: str) -> list:
        """
        Loads our generated dataset as documents for the knowledge base.
        This lets us use our QA data as RAG context too!
        """
        documents = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line.strip())
                messages = record.get("messages", [])

                # Find user question and assistant answer
                question = ""
                answer = ""
                for msg in messages:
                    if msg["role"] == "user":
                        question = msg["content"]
                    elif msg["role"] == "assistant":
                        answer = msg["content"]

                if question and answer:
                    # Combine Q&A into a document chunk
                    text = f"Q: {question}\nA: {answer}"
                    documents.append({
                        "text": text,
                        "source": jsonl_path,
                        "page": 0,
                        "question": question,
                    })
        return documents

    def chunk_document(self, document: dict, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
        """
        Splits a document into overlapping chunks.

        CONCEPT — Sliding window chunking:
            Start at position 0, take `chunk_size` words.
            Advance by (chunk_size - overlap) words.
            Repeat until end of document.

            This ensures that information at chunk boundaries
            appears in both adjacent chunks.
        """
        words = document["text"].split()
        chunks = []
        start = 0
        chunk_id = 0

        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_text = " ".join(words[start:end])

            chunks.append({
                "text": chunk_text,
                "source": document["source"],
                "page": document.get("page", 0),
                "chunk_id": f"{Path(document['source']).stem}_chunk_{chunk_id}",
            })

            chunk_id += 1
            start += chunk_size - overlap

        return chunks


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: EMBEDDING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class EmbeddingEngine:
    """
    Converts text into vector embeddings using a sentence transformer model.

    CONCEPT — What happens inside an embedding model?
        1. Tokenise: "Computer Science fees" → [1234, 567, 890, 2345]
        2. Encode: Pass through transformer layers (BERT-style)
        3. Pool: Average the output token vectors → single 768-dim vector
        4. Normalise: Divide by magnitude → unit vector (for cosine similarity)

    The resulting vector captures the SEMANTIC MEANING of the text.
    Similar meanings → similar vectors (close in vector space).
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        if not ST_AVAILABLE:
            raise ImportError("Run: pip install sentence-transformers")

        print(f"📥 Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"✅ Embedding model loaded (vector dimension: {self.dimension})")

    def embed_texts(self, texts: list, batch_size: int = 32) -> list:
        """
        Converts a list of text strings into a list of embedding vectors.

        Args:
            texts: List of strings to embed
            batch_size: Process this many texts at once (memory trade-off)

        Returns:
            List of numpy arrays, each of shape (embedding_dimension,)
        """
        print(f"🔢 Embedding {len(texts)} texts...")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,  # Normalise for cosine similarity
        )
        print(f"✅ Generated {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")
        return embeddings.tolist()

    def embed_query(self, query: str) -> list:
        """Embeds a single query string."""
        return self.model.encode(
            query,
            normalize_embeddings=True,
        ).tolist()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: VECTOR STORE (ChromaDB)
# ══════════════════════════════════════════════════════════════════════════════

class KnowledgeBase:
    """
    Manages the ChromaDB vector store for the university knowledge base.

    CONCEPT — ChromaDB:
        ChromaDB is an open-source vector database.
        It stores:
        - Text (the actual document chunk)
        - Embedding (the vector representation)
        - Metadata (source, page number, etc.)

        When you query it, it computes cosine similarity between your
        query vector and ALL stored vectors, then returns the top-K matches.

    CONCEPT — Why not just use a regular database?
        SQL/NoSQL: "Find chunks containing the word 'fees'"
        → Misses: "tuition costs", "payment schedule", "amount charged"

        Vector DB: "Find chunks semantically related to 'fees'"
        → Finds: "tuition costs", "payment schedule", "financial obligations"
        → Because all these encode to similar vectors!
    """

    def __init__(self, db_path: str = CHROMA_DB_PATH, collection_name: str = COLLECTION_NAME):
        if not CHROMA_AVAILABLE:
            raise ImportError("Run: pip install chromadb")

        Path(db_path).mkdir(parents=True, exist_ok=True)

        # Persistent client: data survives between sessions
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection_name = collection_name

        # Get or create the collection
        # A "collection" in ChromaDB = a namespace for related embeddings
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            # CONCEPT: distance_function
            # "cosine" = cosine similarity (best for text)
            # "l2" = Euclidean distance (better for numerical data)
            # "ip" = inner product (when vectors are already normalised, same as cosine)
            metadata={"hnsw:space": "cosine"},
        )

        print(f"✅ ChromaDB connected: {len(self.collection.get()['ids'])} documents in store")

    def add_documents(self, chunks: list, embeddings: list):
        """
        Adds document chunks and their embeddings to ChromaDB.

        CONCEPT — ChromaDB document structure:
            ids:        Unique identifier for each chunk (required)
            documents:  The raw text of each chunk
            embeddings: The vector representation of each chunk
            metadatas:  Any additional info (source, page, etc.)
        """
        if not chunks:
            return

        ids = [chunk["chunk_id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [
            {"source": chunk["source"], "page": str(chunk["page"])}
            for chunk in chunks
        ]

        # ChromaDB handles duplicate IDs gracefully with upsert
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(f"✅ Added {len(chunks)} chunks to knowledge base")

    def query(self, query_embedding: list, top_k: int = TOP_K) -> dict:
        """
        Retrieves the most relevant document chunks for a query.

        CONCEPT — HNSW (Hierarchical Navigable Small World):
            ChromaDB uses HNSW for fast approximate nearest-neighbour search.
            Instead of comparing the query to EVERY vector (expensive!),
            HNSW builds a graph structure that lets it find near-neighbours
            in O(log n) time instead of O(n).
            For 10,000 documents: 10,000 comparisons → ~13 comparisons!
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, len(self.collection.get()["ids"])),
            include=["documents", "metadatas", "distances"],
        )
        return results

    def get_count(self) -> int:
        """Returns total number of documents in the knowledge base."""
        return len(self.collection.get()["ids"])


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: RAG PIPELINE — putting it all together
# ══════════════════════════════════════════════════════════════════════════════

class RAGPipeline:
    """
    Complete RAG pipeline: query → retrieve → generate.

    CONCEPT — The full RAG loop:
        1. User asks: "How much are Computer Science fees?"
        2. Embed query: "How much are Computer Science fees?" → [0.23, -0.11, ...]
        3. Search ChromaDB: find top-3 most similar document chunks
        4. Build prompt: system + retrieved chunks + user question
        5. LLM generates: grounded answer with source citations
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        use_local_llm: bool = False,
    ):
        print("🚀 Initialising CampusGPT RAG Pipeline...")

        # Embedding engine
        self.embedder = EmbeddingEngine()

        # Knowledge base
        self.kb = KnowledgeBase()

        # Document loader
        self.loader = DocumentLoader()

        # LLM for generation
        self.llm = None
        self.llm_tokenizer = None
        if use_local_llm and model_path:
            self._load_llm(model_path)

        print("✅ RAG Pipeline ready!")

    def _load_llm(self, model_path: str):
        """Loads the fine-tuned LLM for answer generation."""
        if not TRANSFORMERS_AVAILABLE:
            print("⚠️  transformers not available, skipping LLM load")
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        print(f"📥 Loading LLM from {model_path}...")
        self.llm_tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        print("✅ LLM loaded for RAG generation")

    def build_knowledge_base(self, sources: list):
        """
        Ingests documents into the knowledge base.

        Args:
            sources: List of file paths (PDFs, JSONL datasets, text files)
        """
        print("\n🏗️  Building university knowledge base...")
        all_chunks = []

        for source_path in sources:
            path = Path(source_path)
            print(f"  📄 Processing: {path.name}")

            if path.suffix.lower() == ".pdf":
                pages = self.loader.load_pdf(source_path)
            elif path.suffix.lower() == ".jsonl":
                pages = self.loader.load_dataset_as_documents(source_path)
            elif path.suffix.lower() == ".txt":
                pages = self.loader.load_text_file(source_path)
            else:
                print(f"  ⚠️  Unsupported format: {path.suffix}")
                continue

            for page in pages:
                chunks = self.loader.chunk_document(page)
                all_chunks.extend(chunks)

        if not all_chunks:
            print("⚠️  No documents loaded!")
            return

        print(f"\n📊 Total chunks to embed: {len(all_chunks)}")

        # Embed all chunks
        texts = [c["text"] for c in all_chunks]
        embeddings = self.embedder.embed_texts(texts)

        # Store in ChromaDB
        self.kb.add_documents(all_chunks, embeddings)

        print(f"✅ Knowledge base built: {self.kb.get_count()} chunks stored")

    def retrieve(self, query: str, top_k: int = TOP_K) -> list:
        """
        Retrieves the most relevant passages for a query.

        Returns:
            List of dicts with 'text', 'source', 'similarity_score'
        """
        # Embed the query
        query_embedding = self.embedder.embed_query(query)

        # Search ChromaDB
        results = self.kb.query(query_embedding, top_k=top_k)

        # Format results
        passages = []
        for i in range(len(results["documents"][0])):
            text = results["documents"][0][i]
            metadata = results["metadatas"][0][i]
            distance = results["distances"][0][i]

            # CONCEPT: Converting distance to similarity
            # ChromaDB returns cosine DISTANCE (0 = identical, 2 = opposite)
            # Similarity = 1 - (distance / 2), giving 0–1 range
            similarity = 1 - (distance / 2)

            passages.append({
                "text": text,
                "source": metadata.get("source", "unknown"),
                "page": metadata.get("page", "?"),
                "similarity": round(similarity, 3),
            })

        return passages

    def build_rag_prompt(self, query: str, passages: list) -> str:
        """
        Builds the prompt that combines retrieved context with the user query.

        CONCEPT — Prompt engineering for RAG:
            The prompt structure is critical:
            1. System: Tell the LLM to use the context
            2. Context: The retrieved passages (with source attribution)
            3. Question: The user's actual question
            4. Instruction: Be specific about how to answer

            The key instruction: "Base your answer ONLY on the provided context"
            This reduces hallucination significantly.
        """
        context_parts = []
        for i, passage in enumerate(passages, 1):
            source_name = Path(passage["source"]).stem
            context_parts.append(
                f"[Source {i} — {source_name}, confidence: {passage['similarity']:.0%}]\n"
                f"{passage['text']}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""You are CampusGPT Uganda, an AI assistant for Ugandan university students.

Use ONLY the following university document excerpts to answer the question.
If the answer is not in the provided context, say "I don't have specific information about that in my knowledge base. Please visit the relevant office or check the official university website."

RELEVANT UNIVERSITY DOCUMENTS:
{context}

STUDENT QUESTION: {query}

ANSWER (cite sources using [Source N] notation):"""

        return prompt

    def generate_answer(self, prompt: str) -> str:
        """
        Generates an answer using the LLM given the RAG prompt.
        Falls back to a helpful message if no LLM is loaded.
        """
        if self.llm is None:
            # No LLM loaded — return a template answer for demo
            return (
                "[LLM not loaded — this is a demo response]\n"
                "To enable LLM generation, pass model_path= when creating RAGPipeline.\n"
                "The retrieved context above would be fed to your fine-tuned CampusGPT model."
            )

        import torch
        inputs = self.llm_tokenizer(prompt, return_tensors="pt").to(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        with torch.no_grad():
            outputs = self.llm.generate(
                **inputs,
                max_new_tokens=500,
                temperature=0.3,   # Lower temperature for factual RAG answers
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.llm_tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        answer = self.llm_tokenizer.decode(new_tokens, skip_special_tokens=True)
        return answer.strip()

    def query(self, question: str, verbose: bool = False) -> dict:
        """
        Complete RAG query: retrieves passages and generates answer.

        Args:
            question: The student's question
            verbose: If True, show retrieved passages

        Returns:
            dict with 'answer', 'sources', 'passages'
        """
        if self.kb.get_count() == 0:
            return {
                "answer": "Knowledge base is empty. Run rag_pipeline.py --build first.",
                "sources": [],
                "passages": [],
            }

        # Step 1: Retrieve
        passages = self.retrieve(question)

        if verbose:
            print(f"\n🔍 Retrieved {len(passages)} relevant passages:")
            for i, p in enumerate(passages, 1):
                print(f"  [{i}] {p['source']} (similarity: {p['similarity']:.0%})")
                print(f"      {p['text'][:100]}...")

        # Step 2: Build prompt
        prompt = self.build_rag_prompt(question, passages)

        # Step 3: Generate
        answer = self.generate_answer(prompt)

        # Step 4: Format sources
        sources = [
            f"{Path(p['source']).stem} (p.{p['page']}, {p['similarity']:.0%} match)"
            for p in passages
        ]

        return {
            "answer": answer,
            "sources": sources,
            "passages": passages,
        }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — Build KB or run demo query
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    rag = RAGPipeline()

    if "--build" in sys.argv:
        # Build knowledge base from available documents
        sources = []

        # Add our generated dataset
        dataset_file = "data/processed/combined_all_openai_messages.jsonl"
        if Path(dataset_file).exists():
            sources.append(dataset_file)

        # Add any PDFs in data/raw/
        raw_dir = Path("data/raw")
        if raw_dir.exists():
            sources.extend([str(p) for p in raw_dir.glob("*.pdf")])

        if sources:
            rag.build_knowledge_base(sources)
        else:
            print("⚠️  No sources found. Run data/generate_dataset.py first, then try again.")

    else:
        # Demo query
        print("\n💬 Demo RAG Query")
        print("=" * 50)

        demo_questions = [
            "What are the admission requirements for Computer Science?",
            "How much are the tuition fees?",
            "What is the attendance policy?",
        ]

        for q in demo_questions:
            print(f"\n❓ {q}")
            result = rag.query(q, verbose=True)
            print(f"💬 Answer: {result['answer'][:300]}...")
            print(f"📚 Sources: {', '.join(result['sources'])}")
