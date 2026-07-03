"""
data/synthetic_generator.py
============================
PHASE 2b: Synthetic Data Generation

WHAT THIS FILE DOES:
    Reads university PDFs (prospectus, academic regulations, course outlines)
    and uses an LLM to automatically generate training QA pairs.

WHY SYNTHETIC DATA GENERATION MATTERS:
    - Manual dataset creation is slow and expensive
    - LLMs can generate thousands of QA pairs from documents in minutes
    - This is how industry creates large training sets cheaply
    - Unsloth's documentation specifically recommends this approach

THE PIPELINE:
    PDF Document
       │
       ▼
    Text Extraction (pypdf)
       │
       ▼
    Text Chunking (split into ~500 word passages)
       │
       ▼
    LLM Generation (ask LLM to write 5 QA pairs per chunk)
       │
       ▼
    Deduplication (remove near-identical questions)
       │
       ▼
    Quality Filtering (remove short/bad answers)
       │
       ▼
    Training Dataset (JSONL / OpenAI format)
"""

import json
import os
import re
import hashlib
from pathlib import Path
from typing import Optional

# ─── PDF reading ──────────────────────────────────────────────────────────────
try:
    from pypdf import PdfReader
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("⚠️  pypdf not installed. Run: pip install pypdf")

# ─── HuggingFace pipeline for local LLM generation ───────────────────────────
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: PDF TEXT EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts all text from a PDF file.

    CONCEPT — Why PDFs are tricky:
        PDFs store content as positioned text elements, not flowing paragraphs.
        A naive reader gets garbage output. pypdf is good enough for
        text-heavy academic documents like prospectuses.

    For scanned PDFs (images of text), you need OCR:
        pip install pytesseract pdf2image
        This is a more advanced workflow not covered here.
    """
    if not PDF_AVAILABLE:
        raise ImportError("Run: pip install pypdf")

    reader = PdfReader(pdf_path)
    full_text = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and len(text.strip()) > 50:  # Skip near-empty pages
            # Clean up common PDF artifacts
            text = text.replace('\x00', '')  # Null bytes
            text = re.sub(r'\s+', ' ', text)  # Collapse whitespace
            full_text.append(f"[Page {page_num + 1}]\n{text}")

    combined = "\n\n".join(full_text)
    print(f"✅ Extracted {len(combined):,} characters from {len(reader.pages)} pages")
    return combined


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: TEXT CHUNKING
# ══════════════════════════════════════════════════════════════════════════════

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Splits a long document into overlapping chunks.

    CONCEPT — Why chunking matters:
        LLMs have a context window limit (e.g. 4096 tokens ≈ 3000 words).
        You cannot feed an entire 200-page prospectus to the model at once.
        You split it into manageable chunks, generate QA pairs per chunk,
        then combine all the pairs.

    CONCEPT — Why overlap?
        Information sometimes spans chunk boundaries.
        Overlapping 50 words ensures we don't split mid-concept.

    Args:
        text: The full document text
        chunk_size: Target words per chunk
        overlap: Words to repeat between consecutive chunks

    Returns:
        List of text chunks
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap  # Move forward, minus the overlap

    print(f"✅ Split into {len(chunks)} chunks of ~{chunk_size} words each")
    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: QA GENERATION PROMPT
# ══════════════════════════════════════════════════════════════════════════════

def build_generation_prompt(chunk: str, num_pairs: int = 5) -> str:
    """
    Builds the prompt we send to the LLM to generate QA pairs.

    CONCEPT — Prompt Engineering for data generation:
        The quality of your generated data depends entirely on the quality
        of this prompt. Key principles:
        1. Be specific about the output format (JSON)
        2. Give examples of good questions
        3. Constrain answer quality (detailed, accurate)
        4. Specify the audience (university students in Uganda)
    """
    return f"""You are an expert at creating training datasets for AI assistants.

Based on the following university document excerpt, generate exactly {num_pairs} question-answer pairs.

DOCUMENT EXCERPT:
{chunk}

REQUIREMENTS:
- Questions should be things a Ugandan university student would actually ask
- Answers must be detailed, accurate, and based ONLY on the document content
- Questions should vary in type: factual, procedural, explanatory
- Do NOT invent information not in the document

OUTPUT FORMAT — Respond with ONLY valid JSON, nothing else:
{{
  "qa_pairs": [
    {{
      "question": "...",
      "answer": "..."
    }}
  ]
}}
"""


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: LLM-BASED QA GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_qa_pairs_local(
    chunks: list,
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    pairs_per_chunk: int = 5,
    max_chunks: int = 50,
) -> list:
    """
    Uses a local HuggingFace model to generate QA pairs from text chunks.

    CONCEPT — Why use a local model?
        - Free (no API costs)
        - Works offline
        - Data privacy (your university documents don't leave your machine)
        - Good enough for generating training data (doesn't need to be perfect)

    CONCEPT — Why Qwen2.5-1.5B?
        - Small enough to run on a laptop (CPU or 4GB GPU)
        - Smart enough to generate reasonable QA pairs
        - Fast enough to process 50+ chunks in reasonable time

    Args:
        chunks: Text chunks from the document
        model_name: HuggingFace model to use for generation
        pairs_per_chunk: How many QA pairs to generate per chunk
        max_chunks: Limit chunks to process (to save time during dev)

    Returns:
        List of {"question": ..., "answer": ...} dicts
    """
    if not TRANSFORMERS_AVAILABLE:
        print("❌ transformers not installed. Using fallback template generation.")
        return generate_qa_pairs_template(chunks)

    print(f"🤖 Loading {model_name} for QA generation...")
    print("   (This may take a few minutes the first time — model is being downloaded)")

    generator = pipeline(
        "text-generation",
        model=model_name,
        max_new_tokens=1024,
        do_sample=True,
        temperature=0.7,
        pad_token_id=2,
    )

    all_pairs = []
    chunks_to_process = chunks[:max_chunks]

    for i, chunk in enumerate(chunks_to_process):
        print(f"   Processing chunk {i+1}/{len(chunks_to_process)}...", end="\r")

        prompt = build_generation_prompt(chunk, pairs_per_chunk)

        try:
            result = generator(prompt)[0]["generated_text"]

            # Extract the JSON part from the response
            json_match = re.search(r'\{.*\}', result, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                pairs = data.get("qa_pairs", [])
                all_pairs.extend(pairs)
        except (json.JSONDecodeError, Exception) as e:
            # Skip chunks that fail — this is normal during generation
            pass

    print(f"\n✅ Generated {len(all_pairs)} QA pairs from {len(chunks_to_process)} chunks")
    return all_pairs


def generate_qa_pairs_template(chunks: list) -> list:
    """
    Fallback: generates QA pairs using templates when no LLM is available.
    This is a simplified version for demonstration.
    """
    template_pairs = [
        {
            "question": f"What information is provided about: {chunks[0][:80]}...?",
            "answer": f"Based on the document: {chunks[0][:200]}..."
        }
    ]
    return template_pairs


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: DEDUPLICATION
# ══════════════════════════════════════════════════════════════════════════════

def deduplicate_pairs(pairs: list, similarity_threshold: float = 0.85) -> list:
    """
    Removes near-duplicate questions from the dataset.

    CONCEPT — Why deduplication matters:
        When generating QA pairs from a long document, the LLM will often
        produce very similar questions about the same topic.
        Training on duplicates:
        1. Wastes GPU compute
        2. Overfits the model on repeated patterns
        3. Produces a model that gives the same answer for everything

    METHOD — Fingerprint-based deduplication:
        We compute a 'fingerprint' of each question by:
        1. Lowercasing and removing punctuation
        2. Splitting into word n-grams
        3. Hashing the sorted n-grams
        If two questions have >85% identical n-grams, we drop one.

    This is a simplified version. Production systems use MinHash / LSH.
    """
    def get_ngrams(text: str, n: int = 3) -> set:
        """Gets character n-grams from text."""
        text = re.sub(r'[^a-z0-9\s]', '', text.lower())
        words = text.split()
        return set(' '.join(words[i:i+n]) for i in range(len(words)-n+1))

    def jaccard_similarity(set_a: set, set_b: set) -> float:
        """Jaccard similarity: |intersection| / |union|"""
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    unique_pairs = []
    seen_ngrams = []

    for pair in pairs:
        question = pair.get("question", "")
        if not question:
            continue

        question_ngrams = get_ngrams(question)
        is_duplicate = False

        for seen in seen_ngrams:
            if jaccard_similarity(question_ngrams, seen) > similarity_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            unique_pairs.append(pair)
            seen_ngrams.append(question_ngrams)

    removed = len(pairs) - len(unique_pairs)
    print(f"✅ Deduplication: kept {len(unique_pairs)}/{len(pairs)} pairs (removed {removed} duplicates)")
    return unique_pairs


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6: QUALITY FILTERING
# ══════════════════════════════════════════════════════════════════════════════

def filter_quality(pairs: list) -> list:
    """
    Removes low-quality QA pairs.

    CONCEPT — Quality filtering rules:
        Bad training data hurts more than helps.
        Common problems in generated data:
        1. Too-short answers (LLM gave up)
        2. Too-short questions (vague or uninformative)
        3. Answers that just say "See the document"
        4. Questions that are not questions (no '?' or question word)
    """
    QUESTION_WORDS = {'what', 'how', 'when', 'where', 'why', 'who', 'which', 'can', 'is', 'are', 'do', 'does'}
    BAD_PATTERNS = ['see the document', 'refer to the document', 'not available', 'n/a']

    filtered = []
    for pair in pairs:
        question = pair.get("question", "").strip()
        answer = pair.get("answer", "").strip()

        # Rule 1: Minimum lengths
        if len(question.split()) < 5:
            continue
        if len(answer.split()) < 20:
            continue

        # Rule 2: Must look like a question
        first_word = question.lower().split()[0]
        has_question_mark = '?' in question
        if not has_question_mark and first_word not in QUESTION_WORDS:
            continue

        # Rule 3: Answer must not be a non-answer
        answer_lower = answer.lower()
        if any(bad in answer_lower for bad in BAD_PATTERNS):
            continue

        filtered.append(pair)

    removed = len(pairs) - len(filtered)
    print(f"✅ Quality filter: kept {len(filtered)}/{len(pairs)} pairs (removed {removed} low-quality)")
    return filtered


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7: MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def generate_from_pdf(
    pdf_path: str,
    output_name: Optional[str] = None,
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    pairs_per_chunk: int = 5,
    max_chunks: int = 50,
) -> str:
    """
    Complete pipeline: PDF → cleaned training dataset.

    Args:
        pdf_path: Path to your university PDF (prospectus, regulations, etc.)
        output_name: Name for the output file (default: PDF filename)
        model_name: HuggingFace model to use for generation
        pairs_per_chunk: QA pairs to generate per text chunk
        max_chunks: Maximum chunks to process

    Returns:
        Path to the generated JSONL file
    """
    print(f"\n🎓 Synthetic Data Generator")
    print(f"📄 Input: {pdf_path}")
    print("=" * 50)

    # Step 1: Extract text
    print("\n📖 Step 1: Extracting text from PDF...")
    text = extract_text_from_pdf(pdf_path)

    # Step 2: Chunk text
    print("\n✂️  Step 2: Chunking text...")
    chunks = chunk_text(text, chunk_size=500, overlap=50)

    # Step 3: Generate QA pairs
    print(f"\n🤖 Step 3: Generating QA pairs (up to {max_chunks} chunks × {pairs_per_chunk} pairs)...")
    raw_pairs = generate_qa_pairs_local(chunks, model_name, pairs_per_chunk, max_chunks)

    # Step 4: Deduplicate
    print("\n🔍 Step 4: Deduplicating...")
    deduped_pairs = deduplicate_pairs(raw_pairs)

    # Step 5: Quality filter
    print("\n✅ Step 5: Quality filtering...")
    final_pairs = filter_quality(deduped_pairs)

    # Step 6: Save
    if not output_name:
        output_name = Path(pdf_path).stem
    output_path = OUTPUT_DIR / f"synthetic_{output_name}_openai_messages.jsonl"

    system_prompt = (
        "You are CampusGPT Uganda, an AI-powered university assistant. "
        "Answer student questions accurately based on official university documents."
    )

    with open(output_path, "w", encoding="utf-8") as f:
        for pair in final_pairs:
            record = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": pair["question"]},
                    {"role": "assistant", "content": pair["answer"]},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n🎉 Done! Generated {len(final_pairs)} training examples")
    print(f"📁 Saved to: {output_path}")
    return str(output_path)


# ══════════════════════════════════════════════════════════════════════════════
# DEMO MODE (when no PDF is available)
# ══════════════════════════════════════════════════════════════════════════════

def demo_without_pdf():
    """
    Demonstrates the pipeline using a text string instead of a PDF.
    Run this to test without having a university PDF available.
    """
    sample_text = """
    MUST Academic Regulations 2024

    Chapter 3: Examination Regulations

    3.1 Examination Conduct
    All students must bring their student ID cards to every examination.
    Mobile phones and electronic devices are strictly prohibited in examination halls.
    Students must arrive at least 15 minutes before the scheduled start time.
    Late arrivals of more than 30 minutes will not be admitted.

    3.2 Grading System
    The university uses a 5-point grading scale.
    A grade of A (80-100%) earns 5.0 grade points.
    A grade of B+ (70-79%) earns 4.5 grade points.
    A grade of B (60-69%) earns 4.0 grade points.
    The minimum passing grade is E (40-44%), earning 1.0 grade points.
    Any score below 40% is graded F (Fail, 0.0 points).

    3.3 Supplementary Examinations
    A student who scores between 40% and 49% may be offered a supplementary examination.
    Supplementary examinations are held within 6 weeks of the main examination results.
    The maximum grade achievable in a supplementary examination is 50% (C).
    Students must apply for supplementary examinations within 5 working days of results.
    """

    print("🎓 Demo: Synthetic QA Generation (no PDF required)")
    print("=" * 50)

    # Chunk the text
    chunks = chunk_text(sample_text, chunk_size=100, overlap=20)
    print(f"\nCreated {len(chunks)} chunks")

    # Show what prompt we'd send to the LLM
    print("\n📝 Sample generation prompt:")
    print("-" * 40)
    print(build_generation_prompt(chunks[0], num_pairs=3))
    print("-" * 40)

    # Show simulated output (what an LLM would return)
    simulated_output = [
        {
            "question": "What should students bring to examinations?",
            "answer": "According to MUST Academic Regulations, all students must bring their student ID cards to every examination. Mobile phones and electronic devices are strictly prohibited in examination halls.",
        },
        {
            "question": "What happens if I arrive late to an exam?",
            "answer": "Students who arrive more than 30 minutes after the scheduled start time will not be admitted to the examination. You should arrive at least 15 minutes before the scheduled start time.",
        },
        {
            "question": "What is the grading scale at MUST?",
            "answer": "MUST uses a 5-point grading scale: A (80-100%) = 5.0 points, B+ (70-79%) = 4.5 points, B (60-69%) = 4.0 points. The minimum passing grade is E (40-44%) = 1.0 points. Any score below 40% is an F (0.0 points).",
        },
    ]

    # Demonstrate deduplication and filtering
    deduped = deduplicate_pairs(simulated_output)
    filtered = filter_quality(deduped)

    # Save the demo output
    output_path = OUTPUT_DIR / "synthetic_demo_openai_messages.jsonl"
    system_prompt = "You are CampusGPT Uganda, a university assistant."

    with open(output_path, "w") as f:
        for pair in filtered:
            record = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": pair["question"]},
                    {"role": "assistant", "content": pair["answer"]},
                ]
            }
            f.write(json.dumps(record) + "\n")

    print(f"\n✅ Demo output saved to: {output_path}")
    print(f"   Generated {len(filtered)} examples")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Real PDF mode
        pdf_path = sys.argv[1]
        generate_from_pdf(pdf_path)
    else:
        # Demo mode
        demo_without_pdf()
        print("\n💡 To use with a real PDF:")
        print("   python data/synthetic_generator.py path/to/your/prospectus.pdf")
