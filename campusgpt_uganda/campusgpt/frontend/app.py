"""
frontend/app.py
================
PHASE 6: Gradio Frontend — The CampusGPT University Assistant UI

WHAT IS GRADIO?
═══════════════════════════════════════════════════════════════════════════
Gradio is a Python library for building interactive web UIs for ML models.
Write Python → Get a web app instantly. No HTML/CSS/JS required.
Used by HuggingFace Spaces, researchers, and demo builders worldwide.

Key concepts:
  - gr.Blocks: Custom layout builder (more control than gr.Interface)
  - gr.Chatbot: Pre-built chat component with message history rendering
  - gr.UploadButton: File upload for PDFs
  - gr.State: Persistent state across UI interactions (conversation history)

ARCHITECTURE:
═══════════════════════════════════════════════════════════════════════════
                    ┌─────────────────────────────────┐
                    │          Gradio UI               │
                    │  ┌────────────┐  ┌───────────┐  │
                    │  │  Chatbot   │  │ PDF Upload│  │
                    │  │            │  │           │  │
                    │  │  History   │  │ Source    │  │
                    │  │  display   │  │ Citations │  │
                    │  └────────────┘  └───────────┘  │
                    └──────────────┬──────────────────┘
                                   │
                                   ▼
                         ┌─────────────────┐
                         │   RAG Pipeline  │
                         │  (if PDF loaded)│
                         └────────┬────────┘
                                  │
                                  ▼
                         ┌─────────────────┐
                         │   CampusGPT LLM │
                         │  (fine-tuned)   │
                         └─────────────────┘
"""

import os
import sys
import time
import json
import tempfile
from pathlib import Path
from typing import Optional

# ─── Add project root to path ────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import gradio as gr
    GRADIO_AVAILABLE = True
except ImportError:
    GRADIO_AVAILABLE = False
    print("❌ gradio not installed: pip install gradio")
    sys.exit(1)

try:
    from inference.chat import load_model, generate_response, ConversationManager
    INFERENCE_AVAILABLE = True
except ImportError:
    INFERENCE_AVAILABLE = False
    print("⚠️  Could not import inference module — running in demo mode")

try:
    from rag.rag_pipeline import RAGPipeline
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("⚠️  Could not import RAG pipeline")


# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL STATE
# ══════════════════════════════════════════════════════════════════════════════

MODEL_PATH = os.environ.get("CAMPUSGPT_MODEL", "models/campusgpt_merged")
model = None
tokenizer = None
rag_pipeline = None


def load_models_on_startup():
    """Loads models when the app starts."""
    global model, tokenizer, rag_pipeline

    # Load LLM
    if INFERENCE_AVAILABLE and Path(MODEL_PATH).exists():
        print(f"📥 Loading CampusGPT model from {MODEL_PATH}...")
        model, tokenizer = load_model(MODEL_PATH)
    else:
        print(f"⚠️  Model not found at {MODEL_PATH}. Running in demo mode.")
        print("   Train the model first: python training/finetune.py")

    # Load RAG pipeline
    if RAG_AVAILABLE:
        print("🔍 Initialising RAG pipeline...")
        rag_pipeline = RAGPipeline()


# ══════════════════════════════════════════════════════════════════════════════
# BACKEND FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def chat_with_campusgpt(
    message: str,
    chat_history: list,
    use_rag: bool,
    temperature: float,
    max_tokens: int,
):
    """
    Main chat handler. Called every time the user sends a message.

    Args:
        message:      The user's current message
        chat_history: List of [user_msg, bot_msg] pairs (Gradio format)
        use_rag:      Whether to retrieve context from knowledge base
        temperature:  LLM temperature (0.1=factual, 0.9=creative)
        max_tokens:   Maximum tokens to generate

    Yields:
        Tuples of (updated_history, sources_text) for streaming
    """
    if not message.strip():
        yield chat_history, ""
        return

    # Convert Gradio chat history to messages format
    messages = [{"role": "system", "content": ConversationManager.SYSTEM_PROMPT}]
    for user_msg, bot_msg in chat_history:
        if user_msg:
            messages.append({"role": "user", "content": user_msg})
        if bot_msg:
            messages.append({"role": "assistant", "content": bot_msg})

    sources_text = ""

    # ── RAG: Retrieve relevant context ────────────────────────────────────────
    if use_rag and rag_pipeline and rag_pipeline.kb.get_count() > 0:
        passages = rag_pipeline.retrieve(message, top_k=3)
        if passages:
            # Build context string to inject into the system prompt
            context_parts = []
            for i, p in enumerate(passages, 1):
                source_name = Path(p["source"]).stem
                context_parts.append(
                    f"[Document {i}: {source_name} | Relevance: {p['similarity']:.0%}]\n{p['text']}"
                )
            context = "\n\n".join(context_parts)

            # Inject retrieved context into the last user message
            rag_message = (
                f"Using the following university documents as context, please answer my question.\n\n"
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION: {message}"
            )
            messages.append({"role": "user", "content": rag_message})

            # Format sources for display
            sources_text = "**📚 Sources Retrieved:**\n"
            for i, p in enumerate(passages, 1):
                source_name = Path(p["source"]).stem
                sources_text += f"• [{i}] {source_name} (page {p['page']}, {p['similarity']:.0%} relevance)\n"
    else:
        messages.append({"role": "user", "content": message})

    # ── Generate Response ──────────────────────────────────────────────────────
    if model is None or tokenizer is None:
        # Demo mode: return a simulated response
        demo_response = get_demo_response(message)
        chat_history.append([message, ""])

        # Simulate streaming
        partial = ""
        for word in demo_response.split():
            partial += word + " "
            chat_history[-1][1] = partial
            time.sleep(0.03)  # Simulate token generation delay
            yield chat_history, sources_text

        if not sources_text:
            sources_text = "ℹ️ Running in demo mode (no model loaded)\nTrain the model: `python training/finetune.py`"
        yield chat_history, sources_text
        return

    # Real model generation with streaming
    import torch
    from transformers import TextIteratorStreamer
    from threading import Thread

    device = next(model.parameters()).device
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(device)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    generation_kwargs = dict(
        input_ids=input_ids,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_p=0.9,
        do_sample=temperature > 0.01,
        streamer=streamer,
        pad_token_id=tokenizer.eos_token_id,
    )

    # Run generation in a background thread so we can stream to UI
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # Stream tokens to the Gradio chatbot
    chat_history.append([message, ""])
    for new_token in streamer:
        chat_history[-1][1] += new_token
        yield chat_history, sources_text

    thread.join()


def handle_pdf_upload(files, progress=gr.Progress()):
    """
    Handles PDF upload and ingests documents into the RAG knowledge base.

    Args:
        files: List of uploaded file objects from Gradio

    Returns:
        Status message string
    """
    if not files:
        return "No files uploaded."

    if not RAG_AVAILABLE or rag_pipeline is None:
        return "❌ RAG pipeline not available. Install dependencies first."

    status_parts = []
    progress(0, desc="Processing uploaded files...")

    for i, file in enumerate(files):
        progress((i + 1) / len(files), desc=f"Processing {Path(file.name).name}...")

        try:
            rag_pipeline.build_knowledge_base([file.name])
            status_parts.append(f"✅ {Path(file.name).name} — ingested successfully")
        except Exception as e:
            status_parts.append(f"❌ {Path(file.name).name} — Error: {str(e)[:100]}")

    total_docs = rag_pipeline.kb.get_count() if rag_pipeline else 0
    status_parts.append(f"\n📊 Total documents in knowledge base: {total_docs}")

    return "\n".join(status_parts)


def search_knowledge_base(query: str) -> str:
    """
    Searches the knowledge base and returns formatted results.
    Allows students to directly search documents without going through chat.
    """
    if not query.strip():
        return "Please enter a search query."

    if not RAG_AVAILABLE or rag_pipeline is None:
        return "❌ RAG pipeline not available."

    if rag_pipeline.kb.get_count() == 0:
        return "Knowledge base is empty. Upload some PDFs first."

    passages = rag_pipeline.retrieve(query, top_k=5)
    if not passages:
        return "No relevant passages found for your query."

    result_parts = [f"🔍 Top results for: **{query}**\n"]
    for i, p in enumerate(passages, 1):
        source_name = Path(p["source"]).stem
        result_parts.append(
            f"**[{i}] {source_name}** (page {p['page']}, {p['similarity']:.0%} match)\n"
            f"{p['text'][:300]}{'...' if len(p['text']) > 300 else ''}\n"
        )

    return "\n".join(result_parts)


def get_demo_response(message: str) -> str:
    """Returns a demo response when no model is loaded."""
    message_lower = message.lower()

    if any(word in message_lower for word in ["admission", "requirements", "entry", "apply"]):
        return (
            "**Admission Requirements for Computer Science at MUST:**\n\n"
            "To be admitted, you need:\n"
            "• UACE with at least **2 principal passes** including **Mathematics**\n"
            "• UCE with at least **5 passes** including Mathematics and English\n"
            "• Minimum aggregate of **15 points** at A-Level\n\n"
            "For Diploma entry: A relevant Diploma (Credit or Distinction) in a related field.\n\n"
            "Apply through the UBTEB portal or directly at the MUST Admissions Office.\n\n"
            "*[Demo response — train the model for full capability]*"
        )
    elif any(word in message_lower for word in ["fees", "tuition", "cost", "pay"]):
        return (
            "**Tuition Fees for Computer Science (2024/2025):**\n\n"
            "• Per semester: **UGX 1,800,000 – 2,200,000** (private sponsorship)\n"
            "• Functional fees: ~UGX 310,000/year (medical, library, guild, ICT)\n\n"
            "**Payment Schedule:**\n"
            "• 60% before registration\n"
            "• 40% by Week 8\n\n"
            "Pay via bank transfer or mobile money (MTN/Airtel).\n\n"
            "*[Demo response — train the model for full capability]*"
        )
    elif any(word in message_lower for word in ["graduation", "graduate", "degree", "gpa"]):
        return (
            "**Graduation Requirements:**\n\n"
            "• Complete **120–135 credit units**\n"
            "• Minimum Cumulative GPA of **2.0**\n"
            "• Pass the **Final Year Project**\n"
            "• Complete **8-week Industrial Training**\n"
            "• Clear all fees and library dues\n\n"
            "**Degree Classifications:**\n"
            "| GPA | Classification |\n|-----|---------------|\n"
            "| 4.4–5.0 | First Class |\n| 3.6–4.3 | Upper Second |\n"
            "| 2.8–3.5 | Lower Second |\n| 2.0–2.7 | Pass |\n\n"
            "*[Demo response — train the model for full capability]*"
        )
    else:
        return (
            f"Thank you for your question about: **{message[:60]}**\n\n"
            "I'm CampusGPT Uganda, your university assistant. I can help with:\n"
            "• 🎓 Admissions and entry requirements\n"
            "• 💰 Fees and payment schedules\n"
            "• 📚 Course information and curriculum\n"
            "• 🏫 Academic policies and regulations\n"
            "• 🏠 Hostel accommodation\n"
            "• 📜 Graduation requirements\n\n"
            "*[Demo mode — fine-tune the model for accurate answers: `python training/finetune.py`]*"
        )


# ══════════════════════════════════════════════════════════════════════════════
# GRADIO UI BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_ui():
    """
    Builds and returns the Gradio Blocks interface.

    CONCEPT: gr.Blocks vs gr.Interface
        gr.Interface: Simple wrapper — one input, one output, minimal control
        gr.Blocks: Full layout control — tabs, rows, columns, custom components
        Use Blocks for any non-trivial UI.
    """

    css = """
    .gradio-container { max-width: 1200px !important; margin: auto; }
    .chatbot-container { height: 500px; }
    .source-box { background: #f8f9fa; border-radius: 8px; padding: 12px; font-size: 0.9em; }
    .status-box { background: #e8f5e9; border-radius: 8px; padding: 10px; }
    footer { display: none !important; }
    """

    with gr.Blocks(
        title="CampusGPT Uganda",
        theme=gr.themes.Soft(primary_hue="blue"),
        css=css,
    ) as demo:

        # ── Header ────────────────────────────────────────────────────────────
        gr.Markdown("""
# 🎓 CampusGPT Uganda
### AI-Powered University Assistant

Your intelligent guide to Ugandan university life — admissions, fees, courses, policies, and more.
        """)

        # ── Main tabs ─────────────────────────────────────────────────────────
        with gr.Tabs():

            # ════════════════════════════════════════════════════════════════
            # TAB 1: CHAT
            # ════════════════════════════════════════════════════════════════
            with gr.TabItem("💬 Chat Assistant", id="chat"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            label="CampusGPT Uganda",
                            height=480,
                            show_label=True,
                            elem_classes=["chatbot-container"],
                            avatar_images=(
                                None,
                                "https://api.dicebear.com/7.x/bottts/svg?seed=campusgpt",
                            ),
                        )

                        with gr.Row():
                            msg_input = gr.Textbox(
                                placeholder="Ask about admissions, fees, courses, policies...",
                                show_label=False,
                                scale=5,
                                container=False,
                            )
                            send_btn = gr.Button("Send", variant="primary", scale=1)

                        with gr.Row():
                            clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")
                            example_btn = gr.Button("💡 Try Examples", variant="secondary")

                    with gr.Column(scale=1):
                        sources_display = gr.Markdown(
                            value="*Sources will appear here when RAG is enabled*",
                            label="📚 Retrieved Sources",
                            elem_classes=["source-box"],
                        )

                        gr.Markdown("### ⚙️ Settings")
                        use_rag = gr.Checkbox(
                            label="🔍 Use RAG (retrieve from uploaded documents)",
                            value=False,
                            info="Enable to search uploaded PDFs for answers",
                        )
                        temperature = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=0.3,
                            step=0.1,
                            label="Temperature",
                            info="Lower = more factual, Higher = more creative",
                        )
                        max_tokens = gr.Slider(
                            minimum=100,
                            maximum=1024,
                            value=512,
                            step=50,
                            label="Max Response Length (tokens)",
                        )

                # ── Example questions ─────────────────────────────────────
                gr.Markdown("### 💡 Quick Start Questions")
                examples = gr.Examples(
                    examples=[
                        ["What are the admission requirements for Computer Science at MUST?"],
                        ["How much are the tuition fees per semester?"],
                        ["What is the minimum attendance requirement?"],
                        ["What are the graduation requirements?"],
                        ["How do I apply for hostel accommodation?"],
                        ["What is First Class Honours?"],
                        ["Can I defer my studies?"],
                        ["What programming languages will I learn in Computer Science?"],
                        ["What is the penalty for late fee payment?"],
                        ["How many times can I retake a failed exam?"],
                    ],
                    inputs=msg_input,
                    label="Click any question to ask it:",
                )

            # ════════════════════════════════════════════════════════════════
            # TAB 2: DOCUMENT UPLOAD
            # ════════════════════════════════════════════════════════════════
            with gr.TabItem("📄 Upload Documents", id="upload"):
                gr.Markdown("""
### Upload University Documents

Upload PDFs to expand CampusGPT's knowledge base:
- University Prospectus
- Academic Regulations
- Course Outlines
- Timetables
- Fee Schedules
- Student Handbooks

The documents will be embedded and stored in ChromaDB for RAG-powered answers.
                """)

                with gr.Row():
                    with gr.Column(scale=2):
                        file_upload = gr.File(
                            label="Upload PDF Documents",
                            file_types=[".pdf", ".txt"],
                            file_count="multiple",
                        )
                        upload_btn = gr.Button("📥 Ingest into Knowledge Base", variant="primary")

                    with gr.Column(scale=1):
                        upload_status = gr.Markdown(
                            value="*Upload status will appear here*",
                            label="Status",
                            elem_classes=["status-box"],
                        )

                upload_btn.click(
                    fn=handle_pdf_upload,
                    inputs=[file_upload],
                    outputs=[upload_status],
                )

            # ════════════════════════════════════════════════════════════════
            # TAB 3: DOCUMENT SEARCH
            # ════════════════════════════════════════════════════════════════
            with gr.TabItem("🔍 Search Documents", id="search"):
                gr.Markdown("""
### Search the Knowledge Base

Search directly through uploaded university documents.
This uses semantic search — it finds passages with similar *meaning*, not just matching keywords.
                """)

                with gr.Row():
                    search_input = gr.Textbox(
                        placeholder="e.g. graduation requirements, hostel rules, fee payment...",
                        label="Search Query",
                        scale=4,
                    )
                    search_btn = gr.Button("🔍 Search", variant="primary", scale=1)

                search_results = gr.Markdown(
                    value="*Search results will appear here*",
                    label="Results",
                )

                gr.Examples(
                    examples=[
                        ["graduation requirements GPA"],
                        ["fee payment deadline penalty"],
                        ["hostel curfew rules"],
                        ["exam attendance policy"],
                        ["scholarship application process"],
                    ],
                    inputs=search_input,
                    label="Example searches:",
                )

                search_btn.click(
                    fn=search_knowledge_base,
                    inputs=[search_input],
                    outputs=[search_results],
                )
                search_input.submit(
                    fn=search_knowledge_base,
                    inputs=[search_input],
                    outputs=[search_results],
                )

            # ════════════════════════════════════════════════════════════════
            # TAB 4: ABOUT & LEARNING
            # ════════════════════════════════════════════════════════════════
            with gr.TabItem("📖 About This Project", id="about"):
                gr.Markdown("""
## About CampusGPT Uganda

This project was built to teach the **complete Unsloth fine-tuning ecosystem** through one end-to-end implementation.

### What You've Learned

| Concept | Implementation |
|---------|---------------|
| **Unsloth** | `FastLanguageModel.from_pretrained()` |
| **QLoRA** | `load_in_4bit=True` + `get_peft_model()` |
| **LoRA** | `r=16, lora_alpha=32, target_modules=[...]` |
| **PEFT** | Adapter-based fine-tuning |
| **Dataset formats** | JSONL, Alpaca, OpenAI Messages, ShareGPT |
| **Tokenisation** | `apply_chat_template()` |
| **SFT** | `SFTTrainer` from TRL |
| **Evaluation** | ROUGE, BERTScore, Hallucination Rate |
| **Inference** | Streaming with `TextIteratorStreamer` |
| **RAG** | PDF → Chunks → Embeddings → ChromaDB → LLM |
| **Embeddings** | `SentenceTransformer` (BGE) |
| **Vector search** | ChromaDB cosine similarity |
| **Model export** | LoRA adapters, merged model, GGUF |
| **Ollama** | Local deployment via `Modelfile` |
| **HuggingFace** | `push_to_hub_merged()` |
| **vLLM** | Production inference server |
| **Gradio** | This UI! |

### Tech Stack
- **Fine-tuning**: Unsloth + TRL + PEFT
- **Embeddings**: Sentence Transformers (BGE)
- **Vector DB**: ChromaDB
- **UI**: Gradio
- **Deployment**: Ollama / vLLM / HuggingFace

### Repository Structure
```
campusgpt/
├── data/           Dataset generation
├── training/       Unsloth fine-tuning
├── evaluation/     Quality metrics
├── inference/      CLI chat
├── rag/            Retrieval pipeline
├── embeddings/     Embedding utilities
├── frontend/       This Gradio app
└── deployment/     Ollama + vLLM + HuggingFace
```

Built for learning. Built for Uganda. 🇺🇬
                """)

        # ── Event handlers ────────────────────────────────────────────────────
        def submit_message(message, history, use_rag_val, temp, max_tok):
            if not message.strip():
                yield history, ""
                return
            gen = chat_with_campusgpt(message, history, use_rag_val, temp, max_tok)
            for result in gen:
                yield result

        send_btn.click(
            fn=submit_message,
            inputs=[msg_input, chatbot, use_rag, temperature, max_tokens],
            outputs=[chatbot, sources_display],
        ).then(
            fn=lambda: "",
            outputs=[msg_input],
        )

        msg_input.submit(
            fn=submit_message,
            inputs=[msg_input, chatbot, use_rag, temperature, max_tokens],
            outputs=[chatbot, sources_display],
        ).then(
            fn=lambda: "",
            outputs=[msg_input],
        )

        clear_btn.click(
            fn=lambda: ([], "*Sources will appear here when RAG is enabled*"),
            outputs=[chatbot, sources_display],
        )

    return demo


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🎓 Starting CampusGPT Uganda...")

    # Load models
    load_models_on_startup()

    # Build and launch UI
    demo = build_ui()

    demo.launch(
        server_name="0.0.0.0",   # Allow external connections (for Colab)
        server_port=7860,
        share=True,              # Creates a public URL (useful for Colab/demos)
        show_error=True,
    )
