"""
inference/chat.py
==================
PHASE 5b: Inference — Chatting With Your Fine-Tuned Model

CONCEPT: INFERENCE vs TRAINING
═══════════════════════════════════════════════════════════════════════════
Training:   Model learns from data (slow, GPU-intensive, one-time)
Inference:  Model generates responses to new inputs (fast, can run on CPU)

CONCEPT: THREE INFERENCE MODES
═══════════════════════════════════════════════════════════════════════════
1. GREEDY DECODING
   Always pick the highest-probability next token.
   Pros: Deterministic, consistent
   Cons: Repetitive, boring, can get stuck in loops

2. SAMPLING (temperature > 0)
   Randomly sample from the probability distribution.
   temperature=0.1 → near-deterministic (factual QA)
   temperature=0.7 → balanced creativity/accuracy (recommended)
   temperature=1.5 → very creative/random (creative writing)

3. TOP-P SAMPLING (nucleus sampling)
   Only sample from tokens that together make up the top P% of probability.
   top_p=0.9 → consider only the top 90% probability tokens
   Prevents sampling very unlikely tokens that would seem random.

CONCEPT: STREAMING
═══════════════════════════════════════════════════════════════════════════
Without streaming: user waits for the ENTIRE response, then sees it all at once.
With streaming:    user sees tokens appearing word-by-word as they're generated.
                   Much better UX — feels like the model is "thinking".

Streaming uses TextStreamer from HuggingFace transformers.

CONCEPT: CONVERSATION MEMORY
═══════════════════════════════════════════════════════════════════════════
LLMs are stateless — they have no memory between calls.
Each call is independent.

To maintain conversation history, we:
1. Keep a list of past messages: [{"role": "user", ...}, {"role": "assistant", ...}]
2. Include ALL past messages in every new API call
3. The model "remembers" by having the full context in its window

Limitation: Context window fills up after many turns.
Solution: Summarise or truncate old turns (not implemented here for simplicity).
"""

import sys
import time
from pathlib import Path
from typing import Optional

import torch

# ─── Try Unsloth first (faster inference), fall back to transformers ──────────
try:
    from unsloth import FastLanguageModel
    UNSLOTH_AVAILABLE = True
except ImportError:
    UNSLOTH_AVAILABLE = False

try:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TextStreamer,
        TextIteratorStreamer,
    )
    from threading import Thread
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("❌ transformers not installed: pip install transformers")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_model(model_path: str):
    """
    Loads a model for inference.

    Tries Unsloth first (2× faster) then falls back to standard transformers.

    CONCEPT: for_inference()
        Unsloth's FastLanguageModel.for_inference(model) re-patches the model
        with inference-optimised kernels. This is separate from the training
        kernels and gives ~2× faster token generation.
    """
    print(f"📥 Loading model: {model_path}")

    if UNSLOTH_AVAILABLE:
        print("   Using Unsloth for faster inference...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
        )
        # Switch to inference mode (faster generation kernels)
        FastLanguageModel.for_inference(model)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else "cpu",
        )
        model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"✅ Model loaded on {device}")
    return model, tokenizer


# ══════════════════════════════════════════════════════════════════════════════
# GENERATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def generate_response(
    model,
    tokenizer,
    messages: list,
    max_new_tokens: int = 512,
    temperature: float = 0.3,
    top_p: float = 0.9,
    stream: bool = True,
) -> str:
    """
    Generates a response given a conversation history.

    CONCEPT: max_new_tokens
        Hard limit on tokens generated. Prevents infinite loops.
        300–500 is good for QA answers.
        Higher values for long-form content (essays, reports).

    CONCEPT: temperature
        For CampusGPT: use low temperature (0.1–0.4) for factual university info.
        Higher temperature increases creativity but also hallucination risk.
        Rule: The more factual the task, the lower the temperature.

    Args:
        model:          Loaded language model
        tokenizer:      Corresponding tokenizer
        messages:       Full conversation history as list of dicts
        max_new_tokens: Maximum tokens to generate
        temperature:    Sampling temperature (0.1=factual, 0.7=creative)
        top_p:          Nucleus sampling threshold
        stream:         Whether to stream tokens to stdout

    Returns:
        Generated response string
    """
    device = next(model.parameters()).device

    # Apply chat template — converts messages list to model-specific string
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,   # Adds the "assistant turn" starter
        return_tensors="pt",
    ).to(device)

    if stream:
        # ── Streaming mode ────────────────────────────────────────────────────
        # TextStreamer prints tokens to stdout as they're generated
        streamer = TextStreamer(
            tokenizer,
            skip_prompt=True,        # Don't re-print the input
            skip_special_tokens=True,
        )

        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                streamer=streamer,
                use_cache=True,      # KV cache: reuse key/value computations for speed
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode only the new tokens (not the input)
        new_tokens = outputs[0][input_ids.shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        return response.strip()

    else:
        # ── Non-streaming mode ────────────────────────────────────────────────
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][input_ids.shape[1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ══════════════════════════════════════════════════════════════════════════════
# CONVERSATION MANAGER
# ══════════════════════════════════════════════════════════════════════════════

class ConversationManager:
    """
    Manages multi-turn conversation with memory.

    CONCEPT: Sliding window memory
        When the conversation gets long, we need to manage the context window.
        Strategy 1: Truncate — remove oldest turns (loses context)
        Strategy 2: Summarise — use LLM to summarise old turns (more complex)
        We use Strategy 1 for simplicity.
    """

    SYSTEM_PROMPT = """You are CampusGPT Uganda, an AI-powered university assistant.
You help students, applicants, and staff at Ugandan universities with accurate, 
helpful information about:
- Admissions requirements and procedures
- Tuition fees and payment schedules
- Academic policies and regulations
- Course information and curriculum
- Hostel accommodation and campus life
- Graduation requirements and procedures
- Scholarships and financial aid

Be friendly, clear, and accurate. If unsure about specific details, 
recommend the student visit the relevant office or check the official university website.
Always respond in clear, simple English that is easy for students to understand."""

    def __init__(self, max_turns: int = 10):
        self.history = []
        self.max_turns = max_turns  # Max conversation turns before truncation

    def add_user_message(self, content: str):
        self.history.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str):
        self.history.append({"role": "assistant", "content": content})

    def get_messages(self) -> list:
        """Returns messages list with system prompt prepended."""
        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]

        # If history is too long, keep only the most recent turns
        if len(self.history) > self.max_turns * 2:
            # Keep a summary note + recent turns
            truncated = self.history[-(self.max_turns * 2):]
            messages.append({
                "role": "user",
                "content": "[Earlier conversation was summarised for brevity]"
            })
            messages.append({
                "role": "assistant",
                "content": "Understood. Please continue with your question."
            })
            messages.extend(truncated)
        else:
            messages.extend(self.history)

        return messages

    def clear(self):
        """Clears conversation history."""
        self.history = []
        print("🔄 Conversation cleared.")

    def show_history(self):
        """Prints conversation history."""
        if not self.history:
            print("No conversation history.")
            return
        print("\n📜 Conversation History:")
        print("-" * 40)
        for msg in self.history:
            role = msg["role"].upper()
            content = msg["content"][:100] + "..." if len(msg["content"]) > 100 else msg["content"]
            print(f"[{role}]: {content}")
        print(f"\nTotal turns: {len(self.history) // 2}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI CHAT INTERFACE
# ══════════════════════════════════════════════════════════════════════════════

def run_cli_chat(model_path: str, stream: bool = True):
    """
    Runs an interactive CLI chat session with CampusGPT.

    Features:
    - Streaming token output
    - Conversation memory across turns
    - Special commands (/clear, /history, /exit)
    - Response timing
    """
    print("\n" + "="*60)
    print("🎓 CampusGPT Uganda — University Assistant")
    print("="*60)
    print("Ask me anything about Ugandan university life!")
    print("\nCommands:")
    print("  /clear   → Clear conversation history")
    print("  /history → Show conversation history")
    print("  /exit    → Exit the chat")
    print("  /help    → Show this help")
    print("-"*60 + "\n")

    # Load model
    model, tokenizer = load_model(model_path)
    conv = ConversationManager()

    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()

            # Handle special commands
            if not user_input:
                continue
            if user_input.lower() in ["/exit", "/quit", "exit", "quit"]:
                print("\n👋 Thank you for using CampusGPT Uganda. Goodbye!")
                break
            if user_input.lower() == "/clear":
                conv.clear()
                continue
            if user_input.lower() == "/history":
                conv.show_history()
                continue
            if user_input.lower() == "/help":
                print("Commands: /clear, /history, /exit")
                continue

            # Add user message to history
            conv.add_user_message(user_input)

            # Generate response
            print("\nCampusGPT: ", end="", flush=True)
            start_time = time.time()

            response = generate_response(
                model=model,
                tokenizer=tokenizer,
                messages=conv.get_messages(),
                max_new_tokens=512,
                temperature=0.3,   # Low: factual university info
                top_p=0.9,
                stream=stream,
            )

            elapsed = time.time() - start_time

            # If not streaming, print the response
            if not stream:
                print(response)

            # Show timing
            tokens_generated = len(tokenizer.encode(response))
            tokens_per_sec = tokens_generated / elapsed if elapsed > 0 else 0
            print(f"\n  ⏱️  {elapsed:.1f}s | {tokens_generated} tokens | {tokens_per_sec:.0f} tok/s\n")

            # Add response to history
            conv.add_assistant_message(response)

        except KeyboardInterrupt:
            print("\n\n👋 Chat interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Type /exit to quit or continue chatting.")


# ══════════════════════════════════════════════════════════════════════════════
# BATCH INFERENCE (for evaluation pipelines)
# ══════════════════════════════════════════════════════════════════════════════

def batch_generate(
    model_path: str,
    questions: list,
    system_prompt: str = None,
    temperature: float = 0.3,
) -> list:
    """
    Generates answers for a list of questions without interactive chat.
    Used by the evaluation pipeline.

    Returns:
        List of answer strings
    """
    model, tokenizer = load_model(model_path)

    if system_prompt is None:
        system_prompt = ConversationManager.SYSTEM_PROMPT

    answers = []
    for i, question in enumerate(questions):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        answer = generate_response(model, tokenizer, messages, stream=False, temperature=temperature)
        answers.append(answer)
        print(f"  [{i+1}/{len(questions)}] Done")

    return answers


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Default to the fine-tuned model, fall back to a known model for demo
    default_model = "models/campusgpt_merged"
    if not Path(default_model).exists():
        default_model = "models/campusgpt_lora"
    if not Path(default_model).exists():
        print("⚠️  No fine-tuned model found. Using base model for demo.")
        print("   Train first: python training/finetune.py")
        default_model = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"

    model_path = sys.argv[1] if len(sys.argv) > 1 else default_model
    stream = "--no-stream" not in sys.argv

    run_cli_chat(model_path, stream=stream)
