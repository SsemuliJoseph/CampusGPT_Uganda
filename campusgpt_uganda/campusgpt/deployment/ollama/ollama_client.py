"""
deployment/ollama/ollama_client.py
====================================
Python client for interacting with CampusGPT via Ollama's REST API.

CONCEPT: Why an API client?
    Once Ollama is running, any application can talk to it via HTTP.
    This means your university website, mobile app, or student portal
    can all connect to the same CampusGPT instance.

    Ollama's API is OpenAI-compatible — the same code that works
    with GPT-4 also works with your local CampusGPT model.
"""

import json
import requests
from typing import Generator

OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "campusgpt"


def chat(
    message: str,
    conversation_history: list = None,
    stream: bool = True,
) -> str:
    """
    Sends a message to CampusGPT via Ollama's OpenAI-compatible API.

    CONCEPT: OpenAI-compatible API
        Ollama implements the same /v1/chat/completions endpoint as OpenAI.
        This means you can use the official OpenAI Python SDK to talk to
        your local Ollama model — just change the base_url!

    Args:
        message:              The student's question
        conversation_history: Previous messages for multi-turn chat
        stream:               Whether to stream the response

    Returns:
        The assistant's response as a string
    """
    if conversation_history is None:
        conversation_history = []

    messages = [
        {
            "role": "system",
            "content": (
                "You are CampusGPT Uganda, an AI-powered university assistant "
                "for Ugandan universities. Help students with admissions, fees, "
                "courses, policies, and campus life."
            ),
        }
    ]
    messages.extend(conversation_history)
    messages.append({"role": "user", "content": message})

    if stream:
        return _stream_response(messages)
    else:
        return _single_response(messages)


def _single_response(messages: list) -> str:
    """Non-streaming: waits for the full response."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/v1/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": messages,
            "stream": False,
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def _stream_response(messages: list) -> str:
    """Streaming: prints tokens as they arrive, returns full response."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/v1/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": messages,
            "stream": True,
        },
        stream=True,
        timeout=120,
    )
    response.raise_for_status()

    full_response = ""
    for line in response.iter_lines():
        if not line:
            continue
        line = line.decode("utf-8")
        if line.startswith("data: "):
            line = line[6:]
        if line == "[DONE]":
            break
        try:
            data = json.loads(line)
            delta = data["choices"][0]["delta"].get("content", "")
            if delta:
                print(delta, end="", flush=True)
                full_response += delta
        except json.JSONDecodeError:
            pass

    print()  # Newline after streaming
    return full_response


def check_connection() -> bool:
    """Checks if Ollama is running and the model is available."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        models = response.json().get("models", [])
        model_names = [m["name"] for m in models]
        return any(MODEL_NAME in name for name in model_names)
    except requests.exceptions.ConnectionError:
        return False


def interactive_chat():
    """Runs an interactive CLI chat session via Ollama."""
    print("🎓 CampusGPT Uganda (via Ollama)")
    print("=" * 45)

    if not check_connection():
        print("❌ Cannot connect to Ollama or 'campusgpt' model not found.")
        print("   Run: bash deployment/ollama/deploy_ollama.sh")
        print("   Then: ollama serve")
        return

    print("✅ Connected to Ollama + CampusGPT model")
    print("Type your question, or 'exit' to quit.\n")

    history = []
    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break

            print("CampusGPT: ", end="", flush=True)
            response = chat(user_input, history, stream=True)
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": response})

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


# ── Using the openai SDK with Ollama ─────────────────────────────────────────
def demo_openai_sdk():
    """
    CONCEPT: Drop-in replacement for OpenAI
        Since Ollama is OpenAI-compatible, you can use the openai Python
        package with your local model. Just change the base_url.
        This is huge: any existing OpenAI integration can switch to
        your local fine-tuned model with ONE line change.

    Run: pip install openai
    """
    try:
        from openai import OpenAI
        client = OpenAI(
            base_url=f"{OLLAMA_BASE_URL}/v1",
            api_key="ollama",  # Required but not validated by Ollama
        )
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": "What are the admission requirements for Computer Science?"}
            ],
        )
        print("OpenAI SDK response:")
        print(response.choices[0].message.content)
    except ImportError:
        print("Install: pip install openai")


if __name__ == "__main__":
    interactive_chat()
