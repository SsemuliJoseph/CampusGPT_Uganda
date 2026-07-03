"""
deployment/vllm/deploy_vllm.py
================================
vLLM Production Inference Server for CampusGPT

CONCEPT: WHAT IS vLLM?
═══════════════════════════════════════════════════════════════════════════
vLLM (Very Large Language Model serving) is a high-throughput inference
engine for LLMs in production.

vLLM vs Ollama:
┌─────────────────┬──────────────────────┬─────────────────────────┐
│ Feature         │ Ollama               │ vLLM                    │
├─────────────────┼──────────────────────┼─────────────────────────┤
│ Best for        │ Local / 1 user       │ Production / many users │
│ Throughput      │ ~20-50 tok/s         │ ~500-2000 tok/s         │
│ GPU requirement │ Optional (runs CPU)  │ Required                │
│ Concurrency     │ Single request       │ Batches many requests   │
│ Quantisation    │ GGUF (CPU-friendly)  │ GPTQ / AWQ / FP8       │
│ API             │ OpenAI-compatible    │ OpenAI-compatible       │
│ Memory          │ GGUF (very efficient)│ PagedAttention          │
│ Setup           │ Very easy            │ Moderate                │
└─────────────────┴──────────────────────┴─────────────────────────┘

CONCEPT: PagedAttention (vLLM's key innovation)
    Normal attention: Allocate max_seq_len memory upfront for each request
    → Wastes memory because most sequences are shorter than max_seq_len

    PagedAttention: Allocates memory in small "pages" on demand
    → 2-4× more requests can fit in the same GPU memory
    → Higher throughput (more students served simultaneously)

CONCEPT: Continuous Batching
    Old approach: Process one request at a time (Ollama/llama.cpp default)
    vLLM approach: New requests join the batch mid-generation
    → No request waits for others to finish before starting
    → Much better GPU utilisation

USE CASE:
    Deploy CampusGPT on a university server with one A100 GPU.
    vLLM can handle 50-200 concurrent student queries.
    Ollama would queue them one by one.
"""

import os
import subprocess
import sys
from pathlib import Path


def start_vllm_server(
    model_path: str = "models/campusgpt_merged",
    port: int = 8000,
    gpu_memory_utilisation: float = 0.85,
    max_model_len: int = 4096,
    tensor_parallel_size: int = 1,
):
    """
    Starts the vLLM OpenAI-compatible inference server.

    CONCEPT: tensor_parallel_size
        Splits the model across multiple GPUs.
        1 GPU → tensor_parallel_size=1 (default)
        4 GPUs → tensor_parallel_size=4 (4× memory, 4× throughput)
        Use for models that don't fit on a single GPU.

    CONCEPT: gpu_memory_utilisation
        What fraction of GPU memory vLLM reserves for the model and KV cache.
        0.85 = 85% (safe default — leaves headroom for other processes)
        0.95 = 95% (squeeze more throughput, risk OOM errors)

    CONCEPT: max_model_len
        Maximum sequence length (input + output tokens combined).
        4096 handles most university QA conversations.
        Increase to 8192 for RAG with long documents.

    Args:
        model_path:               Path to merged HuggingFace model
        port:                     HTTP port for the server
        gpu_memory_utilisation:   Fraction of GPU memory to use
        max_model_len:            Maximum sequence length
        tensor_parallel_size:     Number of GPUs to use
    """
    if not Path(model_path).exists():
        print(f"❌ Model not found at {model_path}")
        print("   Run: python training/export.py")
        return

    print(f"🚀 Starting vLLM server for CampusGPT...")
    print(f"   Model: {model_path}")
    print(f"   Port: {port}")
    print(f"   GPU memory: {gpu_memory_utilisation*100:.0f}%")
    print(f"   Max seq len: {max_model_len}")
    print(f"   Tensor parallel: {tensor_parallel_size} GPU(s)")

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--port", str(port),
        "--host", "0.0.0.0",
        "--gpu-memory-utilization", str(gpu_memory_utilisation),
        "--max-model-len", str(max_model_len),
        "--tensor-parallel-size", str(tensor_parallel_size),

        # CONCEPT: served-model-name
        # The model name clients use in API requests.
        # This lets you rename the model without changing the path.
        "--served-model-name", "campusgpt",

        # CONCEPT: enable-prefix-caching
        # If many students ask questions with the same system prompt prefix
        # (which they will!), vLLM caches the KV computations for that prefix.
        # This dramatically reduces latency for repeated system prompts.
        "--enable-prefix-caching",

        # CONCEPT: disable-log-requests
        # Hides verbose per-request logging in production.
        "--disable-log-requests",
    ]

    print(f"\n📡 Server starting at: http://0.0.0.0:{port}")
    print(f"   API base URL: http://localhost:{port}/v1")
    print("\nPress Ctrl+C to stop the server")
    print("-" * 50)

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n🛑 vLLM server stopped")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ vLLM server failed: {e}")
        print("   Make sure vLLM is installed: pip install vllm")


def test_vllm_server(port: int = 8000):
    """
    Tests the running vLLM server with a sample request.
    Uses the OpenAI-compatible chat completions endpoint.
    """
    import requests

    base_url = f"http://localhost:{port}/v1"

    print(f"🧪 Testing vLLM server at {base_url}...")

    # Check server health
    try:
        health = requests.get(f"http://localhost:{port}/health", timeout=5)
        if health.status_code == 200:
            print("✅ Server is healthy")
        else:
            print(f"⚠️  Server returned status {health.status_code}")
            return
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to server. Is it running?")
        print("   Run: python deployment/vllm/deploy_vllm.py --serve")
        return

    # Test chat completion
    response = requests.post(
        f"{base_url}/chat/completions",
        json={
            "model": "campusgpt",
            "messages": [
                {
                    "role": "system",
                    "content": "You are CampusGPT Uganda, a university assistant."
                },
                {
                    "role": "user",
                    "content": "What are the admission requirements for Computer Science?"
                }
            ],
            "max_tokens": 300,
            "temperature": 0.3,
        },
        timeout=60,
    )

    if response.status_code == 200:
        data = response.json()
        answer = data["choices"][0]["message"]["content"]
        usage = data["usage"]
        print(f"✅ Test response received!")
        print(f"   Answer (first 200 chars): {answer[:200]}...")
        print(f"   Tokens used: {usage['total_tokens']} ({usage['prompt_tokens']} prompt + {usage['completion_tokens']} completion)")
    else:
        print(f"❌ Request failed: {response.status_code}")
        print(f"   {response.text[:200]}")


def create_fastapi_wrapper(port: int = 8000):
    """
    Creates a FastAPI wrapper around vLLM for university-specific endpoints.

    CONCEPT: Why wrap vLLM?
        vLLM gives you a generic OpenAI-compatible API.
        A wrapper lets you add:
        - University-specific endpoints (/ask-about-fees, /check-admission)
        - Request logging for analytics
        - Rate limiting (prevent abuse)
        - Authentication (student ID validation)
        - RAG integration (auto-retrieve context)
    """
    wrapper_code = '''"""
FastAPI wrapper for CampusGPT vLLM server.
Adds university-specific endpoints on top of the raw vLLM API.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests
import uvicorn

app = FastAPI(title="CampusGPT Uganda API", version="1.0")

VLLM_URL = "http://localhost:8000/v1/chat/completions"
SYSTEM_PROMPT = """You are CampusGPT Uganda, an AI-powered university assistant.
Help students with admissions, fees, courses, policies, and campus life."""


class QuestionRequest(BaseModel):
    question: str
    student_id: str = None   # Optional: for logging/personalisation
    category: str = None     # Optional: admissions/fees/courses/etc.


class AnswerResponse(BaseModel):
    answer: str
    tokens_used: int
    model: str = "campusgpt"


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "CampusGPT Uganda"}


@app.post("/ask", response_model=AnswerResponse)
def ask_campusgpt(request: QuestionRequest):
    """
    Main Q&A endpoint for CampusGPT.

    Example:
        POST /ask
        {"question": "What are the admission requirements?"}
    """
    response = requests.post(VLLM_URL, json={
        "model": "campusgpt",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": request.question},
        ],
        "max_tokens": 512,
        "temperature": 0.3,
    })

    if response.status_code != 200:
        raise HTTPException(status_code=500, detail="Model inference failed")

    data = response.json()
    return AnswerResponse(
        answer=data["choices"][0]["message"]["content"],
        tokens_used=data["usage"]["total_tokens"],
    )


@app.get("/categories")
def get_categories():
    """Returns the categories CampusGPT can answer about."""
    return {
        "categories": [
            "admissions", "fees", "courses",
            "policies", "hostel", "graduation", "scholarships"
        ]
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9000)
'''
    wrapper_path = Path("deployment/vllm/api_wrapper.py")
    wrapper_path.parent.mkdir(parents=True, exist_ok=True)
    with open(wrapper_path, "w") as f:
        f.write(wrapper_code)
    print(f"✅ FastAPI wrapper created: {wrapper_path}")
    print("   Run: python deployment/vllm/api_wrapper.py")
    print("   API docs: http://localhost:9000/docs")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test_vllm_server()
    elif "--wrapper" in sys.argv:
        create_fastapi_wrapper()
    else:
        # Default: start the server
        model_path = sys.argv[1] if len(sys.argv) > 1 else "models/campusgpt_merged"
        start_vllm_server(model_path=model_path)
