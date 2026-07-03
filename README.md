# CampusGPT Uganda 🎓
### An AI-powered University Assistant — Complete Unsloth Learning Project

---

## What You Will Learn

By completing this project you will master:

| # | Concept | Where It Appears |
|---|---------|-----------------|
| 1 | What Unsloth is | `training/finetune.py` intro comments |
| 2 | Why Unsloth is faster | `training/finetune.py` — kernel fusion explained |
| 3 | LoRA | `training/finetune.py` — `get_peft_model()` |
| 4 | QLoRA | `training/finetune.py` — `load_in_4bit=True` |
| 5 | PEFT | `training/finetune.py` — `peft_config` |
| 6 | Dataset formatting | `data/generate_dataset.py` |
| 7 | Tokenization | `training/finetune.py` — tokenizer section |
| 8 | Chat templates | `training/chat_template.py` |
| 9 | SFT | `training/trainer.py` |
| 10 | Evaluation metrics | `evaluation/evaluate_model.py` |
| 11 | Inference | `inference/chat.py` |
| 12 | RAG | `rag/rag_pipeline.py` |
| 13 | Embedding fine-tuning | `embeddings/embedding_pipeline.py` |
| 14 | Model saving | `training/export.py` |
| 15 | GGUF export | `training/export.py` |
| 16 | Ollama deployment | `deployment/ollama/` |
| 17 | HuggingFace deployment | `deployment/huggingface/` |
| 18 | vLLM deployment | `deployment/vllm/` |
| 19 | Hyperparameter tuning | `training/hyperparams.py` |
| 20 | Synthetic data generation | `data/synthetic_generator.py` |

---

## Project Architecture

```
PDF Documents (Prospectus, Rules, Timetables)
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│                  DATA LAYER                             │
│  generate_dataset.py  │  synthetic_generator.py        │
│  500 Admissions QAs   │  500 Fees QAs                  │
│  500 Policy QAs       │  300 Hostel QAs                │
│  300 Graduation QAs   │  1000 Course QAs               │
└─────────────────────────────────────────────────────────┘
         │                          │
         ▼                          ▼
┌──────────────────┐     ┌──────────────────────────────┐
│  FINE-TUNING     │     │  RAG PIPELINE                │
│  finetune.py     │     │  PDF → Chunks → Embeddings   │
│  Unsloth +       │     │  → ChromaDB → Retrieval      │
│  QLoRA + SFT     │     │  → LLM Answer                │
└──────────────────┘     └──────────────────────────────┘
         │                          │
         ▼                          ▼
┌─────────────────────────────────────────────────────────┐
│                  INFERENCE LAYER                        │
│         chat.py  ←→  rag_pipeline.py                   │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│                  FRONTEND                               │
│              Gradio UI (app.py)                        │
│   Chat │ Upload PDF │ Search │ Citations │ History     │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│                 DEPLOYMENT                              │
│    Ollama (local)  │  vLLM (server)  │  HuggingFace   │
└─────────────────────────────────────────────────────────┘
```

---

## Folder Structure

```
campusgpt/
├── README.md                      ← You are here
├── requirements.txt               ← All dependencies
├── .env.example                   ← Environment variables template
│
├── data/
│   ├── generate_dataset.py        ← Creates all QA datasets
│   ├── synthetic_generator.py     ← PDF → QA pairs via LLM
│   ├── format_converter.py        ← JSONL / Alpaca / ShareGPT converter
│   ├── raw/                       ← Place your university PDFs here
│   └── processed/                 ← Generated datasets land here
│
├── training/
│   ├── finetune.py                ← Main Unsloth fine-tuning script
│   ├── trainer.py                 ← SFTTrainer configuration
│   ├── chat_template.py           ← Chat format utilities
│   ├── hyperparams.py             ← Hyperparameter guide & tuning
│   └── export.py                  ← Save LoRA / merged / GGUF
│
├── evaluation/
│   └── evaluate_model.py          ← Base vs fine-tuned comparison
│
├── inference/
│   └── chat.py                    ← CLI chat with streaming + memory
│
├── rag/
│   ├── rag_pipeline.py            ← Full RAG system
│   ├── loaders/
│   │   └── pdf_loader.py          ← PDF ingestion & chunking
│   └── retrievers/
│       └── chroma_retriever.py    ← ChromaDB vector store
│
├── embeddings/
│   └── embedding_pipeline.py      ← BGE / Qwen Embedding pipeline
│
├── frontend/
│   └── app.py                     ← Gradio university assistant UI
│
├── deployment/
│   ├── ollama/
│   │   └── deploy_ollama.sh       ← Ollama deployment guide + script
│   ├── vllm/
│   │   └── deploy_vllm.py         ← vLLM server setup
│   └── huggingface/
│       └── push_to_hub.py         ← Upload model to HuggingFace Hub
│
├── models/                        ← Downloaded/saved models go here
└── docs/
    └── learning_roadmap.md        ← One-Day Mastery Checklist
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the dataset
python data/generate_dataset.py

# 3. Fine-tune the model (requires GPU)
python training/finetune.py

# 4. Build the RAG knowledge base
python rag/rag_pipeline.py --build

# 5. Launch the Gradio UI
python frontend/app.py
```

---

## Hardware Requirements

| Task | Minimum | Recommended |
|------|---------|-------------|
| Dataset generation | CPU | CPU |
| Embedding pipeline | 4GB RAM | 8GB RAM |
| Fine-tuning (4B model) | 8GB VRAM | 16GB VRAM (A100) |
| Fine-tuning (8B model) | 16GB VRAM | 24GB VRAM |
| Inference (GGUF) | 8GB RAM | 16GB RAM |
| vLLM serving | 24GB VRAM | 40GB+ VRAM |

> **Free option:** Use Google Colab T4 (15GB VRAM) for fine-tuning. All scripts are Colab-compatible.
