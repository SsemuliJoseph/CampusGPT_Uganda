"""
training/export.py
==================
PHASE 4c: Model Export — Saving Your Fine-Tuned Model

CONCEPT: THREE WAYS TO SAVE YOUR MODEL
═══════════════════════════════════════════════════════════════════════════
After training, you have three main export options:

1. LoRA ADAPTERS ONLY (smallest, fastest)
   - Saves only the A and B matrices (~10–100 MB)
   - Requires the base model to be loaded separately at inference time
   - Best for: development, iterating on training, sharing adapters
   - File size: tiny
   - Load time: base model + adapter (needs both)

2. MERGED MODEL (full model, full quality)
   - Merges LoRA adapters INTO the base model weights: W' = W + A×B
   - Result is a standard HuggingFace model (no PEFT dependency)
   - Best for: production deployment, sharing the final model
   - File size: same as base model (~3GB for 3B, ~16GB for 8B in float16)
   - Load time: fast (single file, no merging needed)

3. GGUF FORMAT (for local/offline inference)
   - GGUF = GPT-Generated Unified Format (created by llama.cpp project)
   - Further compressed model for CPU/consumer GPU inference
   - Used by Ollama, LM Studio, llamafile, llama.cpp
   - Quantisation options: Q4_K_M (recommended), Q8_0 (high quality), Q2_K (smallest)
   - Best for: running locally without a GPU, Ollama deployment
   - File size: ~2GB for a 3B model at Q4_K_M

WHICH TO CHOOSE?
   Development & experimentation → LoRA adapters
   Production HuggingFace serving → Merged model
   Local/offline deployment       → GGUF
   You can do all three! (They don't conflict)
"""

import os
from pathlib import Path

try:
    from unsloth import FastLanguageModel
    UNSLOTH_AVAILABLE = True
except ImportError:
    UNSLOTH_AVAILABLE = False


# ─── Paths ────────────────────────────────────────────────────────────────────
LORA_MODEL_PATH = "models/campusgpt_lora"
MERGED_MODEL_PATH = "models/campusgpt_merged"
GGUF_MODEL_PATH = "models/campusgpt_gguf"


# ══════════════════════════════════════════════════════════════════════════════
# OPTION 1: SAVE LORA ADAPTERS
# ══════════════════════════════════════════════════════════════════════════════

def save_lora_adapters(model, tokenizer, output_dir: str = LORA_MODEL_PATH):
    """
    Saves only the LoRA adapter weights (the small A and B matrices).

    Files created:
        adapter_config.json      ← LoRA configuration (r, alpha, target_modules)
        adapter_model.safetensors ← The actual adapter weights
        tokenizer.json           ← Tokeniser vocabulary
        tokenizer_config.json    ← Tokeniser settings

    To load later:
        from peft import PeftModel
        base_model = AutoModelForCausalLM.from_pretrained("base_model_name")
        model = PeftModel.from_pretrained(base_model, "path/to/adapter")
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"💾 Saving LoRA adapters to {output_dir}...")

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Check file sizes
    total_size = sum(f.stat().st_size for f in Path(output_dir).rglob("*") if f.is_file())
    print(f"✅ LoRA adapters saved ({total_size / 1024 / 1024:.1f} MB total)")


# ══════════════════════════════════════════════════════════════════════════════
# OPTION 2: SAVE MERGED MODEL (16-bit)
# ══════════════════════════════════════════════════════════════════════════════

def save_merged_model(model, tokenizer, output_dir: str = MERGED_MODEL_PATH):
    """
    Merges LoRA adapters into the base model and saves the full model.

    CONCEPT — Merging:
        During training, the model computes: W' = W + (A × B) × scaling
        But W (frozen) and A,B (adapters) are stored separately.
        Merging physically combines them: creates a new W' = W + A×B
        The result is a standard model with no PEFT dependency.

    CONCEPT — 16-bit vs 4-bit merged:
        merged_16bit: Saves in float16 (full quality, larger file)
            Best for: vLLM serving, HuggingFace deployment
        merged_4bit: Saves in 4-bit (quantised, smaller file)
            Best for: when memory is tight

    save_method="merged_16bit" is recommended for production.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"🔀 Merging LoRA adapters and saving full model to {output_dir}...")
    print("   (This may take a few minutes...)")

    model.save_pretrained_merged(
        output_dir,
        tokenizer,
        save_method="merged_16bit",
    )

    total_size = sum(f.stat().st_size for f in Path(output_dir).rglob("*") if f.is_file())
    print(f"✅ Merged model saved ({total_size / 1024 / 1024 / 1024:.2f} GB total)")


# ══════════════════════════════════════════════════════════════════════════════
# OPTION 3: EXPORT TO GGUF (for Ollama / llama.cpp)
# ══════════════════════════════════════════════════════════════════════════════

def export_to_gguf(model, tokenizer, output_dir: str = GGUF_MODEL_PATH, quantisation: str = "q4_k_m"):
    """
    Exports the model to GGUF format for use with Ollama and llama.cpp.

    CONCEPT — GGUF:
        GGUF (GPT-Generated Unified Format) is the standard format for
        running LLMs on consumer hardware (CPU/GPU without expensive cloud).

    QUANTISATION OPTIONS (quality vs size trade-off):
        q2_k    → Smallest file, lowest quality (only use if desperate for space)
        q4_0    → 4-bit, fast, decent quality
        q4_k_m  → 4-bit K-quant Medium (RECOMMENDED — best quality/size ratio)
        q5_k_m  → 5-bit, slightly larger, better quality
        q8_0    → 8-bit, largest, near-lossless quality
        f16     → Full float16, no quantisation loss (very large)

    For CampusGPT: q4_k_m is the right choice.
    It gives 90%+ of the quality at 25% of the memory.

    GGUF MODEL SIZES (approximate for 3B model):
        q2_k    → ~1.2 GB
        q4_k_m  → ~2.0 GB (recommended)
        q8_0    → ~3.5 GB
        f16     → ~6.0 GB
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"📦 Exporting to GGUF format ({quantisation}) in {output_dir}...")

    model.save_pretrained_gguf(
        output_dir,
        tokenizer,

        # CONCEPT: quantization_method
        # Controls how aggressively we compress the weights.
        # "q4_k_m" = 4-bit K-quantisation with medium quality
        # Unsloth handles the conversion to llama.cpp's GGUF format automatically.
        quantization_method=quantisation,
    )

    gguf_files = list(Path(output_dir).glob("*.gguf"))
    if gguf_files:
        size = gguf_files[0].stat().st_size / 1024 / 1024 / 1024
        print(f"✅ GGUF file saved: {gguf_files[0].name} ({size:.2f} GB)")
    else:
        print("✅ GGUF export complete")


# ══════════════════════════════════════════════════════════════════════════════
# HUGGINGFACE HUB UPLOAD
# ══════════════════════════════════════════════════════════════════════════════

def push_to_huggingface(model, tokenizer, repo_id: str, save_method: str = "lora"):
    """
    Uploads your model to HuggingFace Hub.

    CONCEPT — HuggingFace Hub:
        A platform for sharing models, datasets, and demos.
        Like GitHub, but for AI models.
        Your model at: https://huggingface.co/{your_username}/{repo_id}

    SETUP (one time):
        1. Create account at huggingface.co
        2. Get your token: huggingface.co/settings/tokens
        3. Run: huggingface-cli login

    SAVE METHOD OPTIONS:
        "lora"        → Upload only the adapter (small, fast)
        "merged_16bit" → Upload full merged model in float16
        "gguf"        → Upload GGUF files (good for community use)

    VISIBILITY:
        By default, the repo is PRIVATE.
        Change to public in HuggingFace settings after verifying quality.
    """
    print(f"☁️  Pushing to HuggingFace Hub: {repo_id}")
    print(f"   Save method: {save_method}")

    if save_method == "lora":
        # Push just the adapter (small, quick)
        model.push_to_hub_merged(
            repo_id,
            tokenizer,
            save_method="lora",
            token=os.environ.get("HF_TOKEN"),
        )
    elif save_method == "merged_16bit":
        model.push_to_hub_merged(
            repo_id,
            tokenizer,
            save_method="merged_16bit",
            token=os.environ.get("HF_TOKEN"),
        )
    elif save_method == "gguf":
        model.push_to_hub_gguf(
            repo_id,
            tokenizer,
            quantization_method="q4_k_m",
            token=os.environ.get("HF_TOKEN"),
        )

    print(f"✅ Model pushed to: https://huggingface.co/{repo_id}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — Run all export options
# ══════════════════════════════════════════════════════════════════════════════

def main():
    """
    Loads the trained model and exports in all three formats.
    Run this AFTER training/finetune.py has completed.
    """
    if not UNSLOTH_AVAILABLE:
        print("❌ Unsloth required for export. Install: pip install unsloth")
        return

    if not Path(LORA_MODEL_PATH).exists():
        print(f"❌ No trained model found at {LORA_MODEL_PATH}")
        print("   Run training/finetune.py first.")
        return

    print("📤 CampusGPT — Model Export")
    print("=" * 50)

    # Load the trained model (with adapters)
    print(f"📥 Loading trained model from {LORA_MODEL_PATH}...")
    from training.finetune import MODEL_NAME, MAX_SEQ_LENGTH, DTYPE, LOAD_IN_4BIT

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=LORA_MODEL_PATH,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )
    print("✅ Model loaded")

    # ── Export Option 1: LoRA adapters ────────────────────────────────────
    print("\n" + "="*50)
    print("EXPORT 1/3: LoRA Adapters")
    save_lora_adapters(model, tokenizer)

    # ── Export Option 2: Merged model ─────────────────────────────────────
    print("\n" + "="*50)
    print("EXPORT 2/3: Merged 16-bit Model")
    save_merged_model(model, tokenizer)

    # ── Export Option 3: GGUF ─────────────────────────────────────────────
    print("\n" + "="*50)
    print("EXPORT 3/3: GGUF (for Ollama)")
    export_to_gguf(model, tokenizer)

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "="*50)
    print("✅ All exports complete!")
    print("\nYour exported models:")
    print(f"  📁 LoRA adapters:  {LORA_MODEL_PATH}/")
    print(f"  📁 Merged model:   {MERGED_MODEL_PATH}/")
    print(f"  📁 GGUF:           {GGUF_MODEL_PATH}/")
    print("\nNext steps:")
    print("  Ollama:      deployment/ollama/deploy_ollama.sh")
    print("  vLLM:        deployment/vllm/deploy_vllm.py")
    print("  HuggingFace: deployment/huggingface/push_to_hub.py")


if __name__ == "__main__":
    main()
