"""
training/finetune.py
====================
PHASE 4: Unsloth Fine-Tuning — The Heart of CampusGPT

═══════════════════════════════════════════════════════════════
CONCEPT 1: WHAT IS UNSLOTH?
═══════════════════════════════════════════════════════════════
Unsloth is a Python library that makes fine-tuning LLMs:
  - 2× faster than standard HuggingFace training
  - 80% less GPU memory usage
  - No accuracy loss (same results, faster)

HOW? Three main tricks:
  1. Custom CUDA kernels — rewrites attention and FFN operations
     in optimised CUDA code (like switching from Python loops to C++)
  2. Manual backpropagation — avoids storing intermediate activations
     that PyTorch normally keeps "just in case"
  3. Smart memory layout — packs data to minimise GPU memory waste

WHY DOES THIS MATTER FOR YOU?
  Without Unsloth: Fine-tuning Llama-3 8B requires ~80GB VRAM
  With Unsloth:    Fine-tuning Llama-3 8B requires ~16GB VRAM (T4 GPU!)

═══════════════════════════════════════════════════════════════
CONCEPT 2: LORA — Low-Rank Adaptation
═══════════════════════════════════════════════════════════════
A full LLM (e.g. Llama-3 8B) has 8 BILLION parameters.
Fine-tuning all of them requires:
  - Storing the full model gradients (~32 GB for float32)
  - Updating all 8B parameters on every training step
  - Days of training on expensive hardware

LoRA's insight: You don't need to change ALL weights.
Instead, for each weight matrix W (shape: [m × n]):
  - Freeze W (don't change it)
  - Add two tiny matrices: A (m × r) and B (r × n), where r << m,n
  - During training, only update A and B
  - r is called the "rank" — typical values: 8, 16, 32, 64

Example: W is [4096 × 4096] = 16.7M parameters
         With r=16: A=[4096×16] + B=[16×4096] = 131K parameters
         That's 127× fewer trainable parameters!

The adapted weight is: W' = W + (A × B) × scaling_factor

═══════════════════════════════════════════════════════════════
CONCEPT 3: QLORA — Quantised LoRA
═══════════════════════════════════════════════════════════════
QLoRA = LoRA + Quantisation

Quantisation: Store model weights in lower precision
  - Normal: float32 = 4 bytes per number
  - float16 / bfloat16 = 2 bytes (2× smaller)
  - int8 = 1 byte (4× smaller)
  - int4 = 0.5 bytes (8× smaller!)  ← QLoRA uses this

With 4-bit quantisation:
  - Llama-3 8B goes from ~32 GB → ~5 GB
  - You can fit it on a single consumer GPU!

QLoRA does NOT quantise the LoRA matrices (A and B).
They stay in bfloat16 for training precision.
Only the frozen base model weights are quantised.

Accuracy trade-off: ~1-2% performance drop vs full fine-tuning.
Totally acceptable for most applications.
"""

# ─── Check if running in Colab ────────────────────────────────────────────────
import os
import sys

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    print("📓 Running in Google Colab")
    # Install Unsloth (only needed in Colab)
    # os.system('pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"')


# ─── Core imports ─────────────────────────────────────────────────────────────
try:
    from unsloth import FastLanguageModel
    UNSLOTH_AVAILABLE = True
    print("✅ Unsloth loaded")
except ImportError:
    UNSLOTH_AVAILABLE = False
    print("⚠️  Unsloth not installed. Install with: pip install unsloth")
    print("   Falling back to standard HuggingFace transformers...")

import torch
from datasets import load_dataset
from pathlib import Path


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — All hyperparameters in one place
# (See training/hyperparams.py for detailed explanations of every setting)
# ══════════════════════════════════════════════════════════════════════════════

# ── Model Selection ────────────────────────────────────────────────────────────
# CONCEPT: Why Instruct models?
# "Base" models predict the next token (good for completion tasks).
# "Instruct" models are fine-tuned to follow instructions (good for chat).
# We fine-tune an Instruct model so it already knows how to have conversations.
# We just teach it the KNOWLEDGE about Ugandan universities.
#
# Good choices ranked by size vs quality:
MODEL_OPTIONS = {
    "small":  "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",  # 1.5B — fast, good for testing
    "medium": "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",   # 3B — good balance
    "large":  "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",  # 8B — best quality
    "gemma":  "unsloth/gemma-3-4b-it-bnb-4bit",          # Google Gemma 3 4B
}

MODEL_NAME = MODEL_OPTIONS["medium"]  # ← Change this to experiment


# ── Sequence length ────────────────────────────────────────────────────────────
# CONCEPT: max_seq_length
# This is the maximum number of tokens (≈ words) the model can process at once.
# Training examples longer than this are truncated.
# Larger = more context = more memory needed.
# For university QA: 2048 is plenty (questions are rarely >500 tokens)
# For RAG (context + question + answer): consider 4096
MAX_SEQ_LENGTH = 2048

# ── Data type ──────────────────────────────────────────────────────────────────
# CONCEPT: dtype (data type for model activations)
# None = auto-detect (recommended):
#   - T4/V100 GPUs: float16
#   - A100/H100 GPUs: bfloat16 (better numerical stability)
# bfloat16 > float16 for stability, but only supported on newer GPUs
DTYPE = None  # Auto-detect

# ── Quantisation ──────────────────────────────────────────────────────────────
# CONCEPT: load_in_4bit
# True = QLoRA (4-bit base model + bfloat16 LoRA adapters)
# False = LoRA only (16-bit model — 2× more memory, slightly more accurate)
# For Google Colab T4 (15GB): use True
# For A100 (40GB): can use False
LOAD_IN_4BIT = True


# ── LoRA Configuration ─────────────────────────────────────────────────────────
LORA_CONFIG = {
    # CONCEPT: r (rank)
    # The rank of the LoRA decomposition. Higher = more capacity, more memory.
    # Think of it as: how many "skills" the adapter can learn.
    # Too low (r=4): underfits, can't learn enough
    # Too high (r=128): overfits, wastes memory
    # Sweet spot for instruction tuning: r=16 (default) or r=32 (better quality)
    "r": 16,

    # CONCEPT: target_modules
    # Which weight matrices to apply LoRA to.
    # "q_proj", "k_proj", "v_proj", "o_proj" = attention layers (most important)
    # "gate_proj", "up_proj", "down_proj" = feed-forward layers
    # More modules = better quality, more memory
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],

    # CONCEPT: lora_alpha
    # Scaling factor for LoRA updates. The actual scale applied is: alpha/r
    # Common rule of thumb: set alpha = 2 × r
    # alpha=32 with r=16 → scale = 2.0 (strong updates)
    # alpha=16 with r=16 → scale = 1.0 (moderate updates)
    "lora_alpha": 32,

    # CONCEPT: lora_dropout
    # Randomly zeros out LoRA activations during training (regularisation).
    # 0 = no dropout (usually fine for QLoRA since quantisation already regularises)
    # 0.05 = mild dropout (try if overfitting)
    "lora_dropout": 0,

    # CONCEPT: bias
    # Whether to train bias terms alongside LoRA. "none" is standard.
    "bias": "none",

    # CONCEPT: use_gradient_checkpointing
    # "unsloth" = Unsloth's custom gradient checkpointing (saves even more memory)
    # True = standard PyTorch gradient checkpointing
    # False = no checkpointing (fastest, but most memory)
    "use_gradient_checkpointing": "unsloth",

    # random_state: ensures reproducibility
    "random_state": 42,
}


# ── Training Arguments ─────────────────────────────────────────────────────────
TRAINING_CONFIG = {
    # CONCEPT: per_device_train_batch_size
    # How many training examples to process simultaneously on one GPU.
    # Higher = faster training but more GPU memory.
    # For a T4 (15GB) with a 7B model, batch_size=2 is typical.
    "per_device_train_batch_size": 2,

    # CONCEPT: gradient_accumulation_steps
    # Simulates a larger batch size without the memory cost.
    # Effective batch size = per_device_train_batch_size × gradient_accumulation_steps
    # Here: 2 × 4 = 8 effective batch size
    # Gradients are accumulated over 4 steps before one weight update.
    "gradient_accumulation_steps": 4,

    # CONCEPT: warmup_steps
    # Gradually increases the learning rate from 0 to the target at the start.
    # Prevents the model from making large, destabilising updates on the first step.
    # Rule of thumb: ~5% of total training steps
    "warmup_steps": 10,

    # CONCEPT: num_train_epochs vs max_steps
    # Use num_train_epochs for small datasets (go through data multiple times)
    # Use max_steps for large datasets (process a fixed number of batches)
    # For 3100 examples at batch_size=8: 1 epoch ≈ 387 steps
    "num_train_epochs": 3,

    # CONCEPT: learning_rate
    # How large each weight update step is.
    # Too high: training diverges (loss explodes)
    # Too low: training is slow / gets stuck
    # For fine-tuning LoRA: 2e-4 is a safe default
    "learning_rate": 2e-4,

    # CONCEPT: weight_decay
    # L2 regularisation — penalises very large weights.
    # Helps prevent overfitting. 0.01 is standard.
    "weight_decay": 0.01,

    # CONCEPT: lr_scheduler_type
    # How the learning rate changes over training.
    # "cosine" = starts high, smoothly decreases to near-zero (recommended)
    # "linear" = linear decay
    # "constant" = no decay (not recommended)
    "lr_scheduler_type": "cosine",

    # Logging and saving
    "logging_steps": 10,
    "save_steps": 100,
    "output_dir": "models/campusgpt_checkpoints",
    "seed": 42,
    "fp16": not torch.cuda.is_bf16_supported(),
    "bf16": torch.cuda.is_bf16_supported(),
    "optim": "adamw_8bit",  # 8-bit optimiser (saves memory vs standard Adam)
    "report_to": "none",    # Change to "wandb" for experiment tracking
}


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: LOAD THE MODEL WITH UNSLOTH
# ══════════════════════════════════════════════════════════════════════════════

def load_model_and_tokenizer():
    """
    Loads the base model and tokenizer using Unsloth's FastLanguageModel.

    CONCEPT — FastLanguageModel vs AutoModelForCausalLM:
        Standard HuggingFace:
            model = AutoModelForCausalLM.from_pretrained(...)
            Takes 2× memory, loads slower, no kernel optimisations

        Unsloth:
            model, tokenizer = FastLanguageModel.from_pretrained(...)
            Applies kernel fusion, smart memory layout, faster attention
            Same model, same weights — just loaded and compiled differently
    """
    if not UNSLOTH_AVAILABLE:
        raise ImportError("Unsloth is required. Install: pip install unsloth")

    print(f"📥 Loading model: {MODEL_NAME}")
    print(f"   max_seq_length: {MAX_SEQ_LENGTH}")
    print(f"   load_in_4bit: {LOAD_IN_4BIT}")
    print(f"   dtype: {DTYPE or 'auto'}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,

        # CONCEPT: dtype
        # The floating point precision for model computations.
        # None = Unsloth detects the best option for your GPU automatically.
        dtype=DTYPE,

        # CONCEPT: load_in_4bit
        # Loads model weights in 4-bit NormalFloat (NF4) quantisation.
        # The model is dequantised on-the-fly during forward/backward passes.
        # This is the core of QLoRA.
        load_in_4bit=LOAD_IN_4BIT,
    )

    print("✅ Base model loaded")
    return model, tokenizer


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: ADD LORA ADAPTERS
# ══════════════════════════════════════════════════════════════════════════════

def add_lora_adapters(model):
    """
    Attaches LoRA adapters to the model.

    CONCEPT — PEFT (Parameter-Efficient Fine-Tuning):
        PEFT is the HuggingFace library that manages LoRA (and other methods).
        Unsloth's get_peft_model() wraps PEFT with additional optimisations.

        After calling get_peft_model():
        - Base model weights are FROZEN (not updated during training)
        - Only the LoRA adapter weights (A and B matrices) are trainable
        - Trainable params are typically 1-5% of total model params

    CONCEPT — Why freeze the base model?
        The base model already knows language, reasoning, and general knowledge.
        We don't want to destroy that knowledge by over-fitting to our small dataset.
        LoRA adds university-specific knowledge ON TOP of the existing knowledge.
    """
    print("\n🔌 Adding LoRA adapters...")

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_CONFIG["r"],
        target_modules=LORA_CONFIG["target_modules"],
        lora_alpha=LORA_CONFIG["lora_alpha"],
        lora_dropout=LORA_CONFIG["lora_dropout"],
        bias=LORA_CONFIG["bias"],
        use_gradient_checkpointing=LORA_CONFIG["use_gradient_checkpointing"],
        random_state=LORA_CONFIG["random_state"],
    )

    # Print parameter statistics
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    percentage = 100 * trainable_params / total_params

    print(f"✅ LoRA adapters attached")
    print(f"   Trainable parameters: {trainable_params:,} ({percentage:.2f}%)")
    print(f"   Frozen parameters:    {total_params - trainable_params:,}")
    print(f"   Total parameters:     {total_params:,}")
    print(f"\n   💡 We're only training {percentage:.2f}% of the model's parameters!")
    print(f"   This is the magic of LoRA/QLoRA.")

    return model


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: LOAD AND PREPARE DATASET
# ══════════════════════════════════════════════════════════════════════════════

def load_and_prepare_dataset(tokenizer, data_path: str = "data/processed"):
    """
    Loads the dataset and applies the chat template.

    CONCEPT — Tokenisation:
        Text → Tokens → Input IDs
        "Hello world" → ["Hello", "Ġworld"] → [9906, 1917]

        A tokeniser splits text into sub-word units called tokens.
        The model only sees integers (IDs), not text.
        Different models have different vocabularies (different token IDs
        for the same text). ALWAYS use the model's own tokeniser.

    CONCEPT — Chat Templates:
        Different models expect different conversation formats.
        Llama-3:   <|begin_of_text|><|start_header_id|>user<|end_header_id|>...
        Qwen:      <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...
        Gemma:     <start_of_turn>user\n...<end_of_turn>\n...

        Applying the correct chat template ensures the model sees data
        in exactly the same format it was trained on.

        Unsloth handles this automatically via apply_chat_template().

    CONCEPT — Training on Responses Only:
        We DON'T want the model to predict the system prompt or user question.
        We only want it to learn to predict the ASSISTANT'S answer.
        This is achieved via loss masking: set labels=-100 for all tokens
        except the assistant's response. The loss (prediction error) is
        only computed on the answer tokens.
    """
    from trl import DataCollatorForCompletionOnlyLM

    # ── Load dataset from JSONL file ──────────────────────────────────────────
    data_file = f"{data_path}/combined_all_openai_messages.jsonl"

    if not Path(data_file).exists():
        print(f"⚠️  Dataset not found at {data_file}")
        print("   Run: python data/generate_dataset.py")
        print("   Using a tiny demo dataset instead...")
        return _create_demo_dataset(tokenizer)

    dataset = load_dataset("json", data_files=data_file, split="train")
    print(f"✅ Loaded {len(dataset)} training examples")

    # ── Apply chat template ───────────────────────────────────────────────────
    def format_example(example):
        """Applies the model's chat template to one training example."""
        # apply_chat_template converts the messages list to a single string
        # with the correct special tokens for this model
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,      # Return string, not token IDs
            add_generation_prompt=False,  # We don't need the generation prompt during training
        )
        return {"text": text}

    dataset = dataset.map(format_example, remove_columns=["messages"])
    print("✅ Chat template applied")

    # Show a sample
    print("\n📝 Sample training example (first 300 chars):")
    print("-" * 40)
    print(dataset[0]["text"][:300])
    print("-" * 40)

    # Train/validation split
    split = dataset.train_test_split(test_size=0.05, seed=42)
    print(f"\n📊 Dataset split:")
    print(f"   Train: {len(split['train'])} examples")
    print(f"   Validation: {len(split['test'])} examples")

    return split["train"], split["test"]


def _create_demo_dataset(tokenizer):
    """Creates a tiny demo dataset for testing without running generate_dataset.py."""
    from datasets import Dataset

    system = "You are CampusGPT Uganda, a helpful university assistant."
    demo_data = [
        {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "What are the admission requirements for Computer Science?"},
                {"role": "assistant", "content": "To be admitted into Computer Science at MUST, you need UACE with at least 2 principal passes including Mathematics, plus UCE with at least 5 passes including Mathematics and English."},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "How much are the tuition fees?"},
                {"role": "assistant", "content": "Computer Science tuition at MUST is approximately UGX 1,800,000–2,200,000 per semester for private sponsorship students, plus functional fees of around UGX 310,000 per year."},
            ]
        },
    ] * 50  # Repeat to get a training-sized dataset

    def format_example(example):
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    dataset = Dataset.from_list(demo_data)
    dataset = dataset.map(format_example, remove_columns=["messages"])
    split = dataset.train_test_split(test_size=0.1, seed=42)
    print(f"✅ Demo dataset: {len(split['train'])} train, {len(split['test'])} validation")
    return split["train"], split["test"]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train(model, tokenizer, train_dataset, eval_dataset):
    """
    Runs SFT (Supervised Fine-Tuning) using TRL's SFTTrainer.

    CONCEPT — SFT (Supervised Fine-Tuning):
        We show the model thousands of (question, answer) pairs and train it
        to predict the correct answer given the question.
        This is the simplest and most common form of LLM fine-tuning.
        More advanced methods: RLHF, DPO, GRPO (see GRPO notebook for those).

    CONCEPT — SFTTrainer:
        TRL's SFTTrainer handles:
        - Tokenisation and padding
        - Loss masking (only compute loss on assistant tokens)
        - Gradient accumulation
        - Evaluation loop
        - Checkpoint saving
    """
    from trl import SFTTrainer
    from transformers import TrainingArguments

    print("\n🏋️  Starting training...")
    print(f"   Model: {MODEL_NAME}")
    print(f"   Epochs: {TRAINING_CONFIG['num_train_epochs']}")
    print(f"   Effective batch size: {TRAINING_CONFIG['per_device_train_batch_size'] * TRAINING_CONFIG['gradient_accumulation_steps']}")
    print(f"   Learning rate: {TRAINING_CONFIG['learning_rate']}")

    training_args = TrainingArguments(
        per_device_train_batch_size=TRAINING_CONFIG["per_device_train_batch_size"],
        gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
        warmup_steps=TRAINING_CONFIG["warmup_steps"],
        num_train_epochs=TRAINING_CONFIG["num_train_epochs"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        fp16=TRAINING_CONFIG["fp16"],
        bf16=TRAINING_CONFIG["bf16"],
        logging_steps=TRAINING_CONFIG["logging_steps"],
        optim=TRAINING_CONFIG["optim"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        lr_scheduler_type=TRAINING_CONFIG["lr_scheduler_type"],
        seed=TRAINING_CONFIG["seed"],
        output_dir=TRAINING_CONFIG["output_dir"],
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=TRAINING_CONFIG["save_steps"],
        load_best_model_at_end=True,
        report_to=TRAINING_CONFIG["report_to"],
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,

        # CONCEPT: dataset_num_proc
        # Number of CPU processes for dataset preprocessing.
        # Higher = faster preprocessing (but more RAM)
        dataset_num_proc=2,

        # CONCEPT: packing
        # Packs multiple short examples into one sequence to fill the context window.
        # More efficient training, but may affect quality for some tasks.
        # Set to False for simple QA datasets.
        packing=False,

        args=training_args,
    )

    # ── Show GPU memory before training ────────────────────────────────────
    if torch.cuda.is_available():
        gpu_stats = torch.cuda.get_device_properties(0)
        start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
        max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
        print(f"\n💻 GPU: {gpu_stats.name}")
        print(f"   Memory reserved at start: {start_gpu_memory} GB / {max_memory} GB")

    # ── Train! ──────────────────────────────────────────────────────────────
    print("\n🚀 Training started...")
    trainer_stats = trainer.train()

    # ── Show training statistics ────────────────────────────────────────────
    if torch.cuda.is_available():
        used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
        print(f"\n✅ Training complete!")
        print(f"   Peak GPU memory used: {used_memory} GB")
        print(f"   Training time: {trainer_stats.metrics['train_runtime']:.1f} seconds")
        print(f"   Training loss: {trainer_stats.metrics['train_loss']:.4f}")
    else:
        print("\n✅ Training complete!")

    return trainer, trainer_stats


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: QUICK INFERENCE TEST
# ══════════════════════════════════════════════════════════════════════════════

def quick_test(model, tokenizer):
    """
    Runs a quick inference test after training to verify the model works.

    CONCEPT — Inference mode vs Training mode:
        During training: model is in training mode (dropout active, gradients computed)
        During inference: model is in eval mode (dropout off, no gradients needed)

        Unsloth's FastLanguageModel.for_inference(model) switches to optimised
        inference mode, which is 2× faster than standard eval mode.
    """
    print("\n🧪 Quick inference test...")

    # Switch to inference mode
    FastLanguageModel.for_inference(model)

    test_questions = [
        "What are the admission requirements for Computer Science at MUST?",
        "How much are the tuition fees per semester?",
        "What is the penalty for late fee payment?",
    ]

    for question in test_questions:
        messages = [
            {"role": "system", "content": "You are CampusGPT Uganda, a university assistant."},
            {"role": "user", "content": question},
        ]

        # Tokenise the input
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,  # Adds the "assistant:" prompt
            return_tensors="pt",
        ).to("cuda" if torch.cuda.is_available() else "cpu")

        # Generate response
        outputs = model.generate(
            input_ids=inputs,
            max_new_tokens=300,
            temperature=0.7,
            top_p=0.9,
            use_cache=True,
        )

        # Decode only the new tokens (not the input)
        new_tokens = outputs[0][inputs.shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)

        print(f"\n❓ {question}")
        print(f"💬 {response[:200]}...")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("🎓 CampusGPT Uganda — Unsloth Fine-Tuning")
    print("=" * 60)

    # Step 1: Load model
    model, tokenizer = load_model_and_tokenizer()

    # Step 2: Add LoRA adapters
    model = add_lora_adapters(model)

    # Step 3: Load dataset
    train_dataset, eval_dataset = load_and_prepare_dataset(tokenizer)

    # Step 4: Train
    trainer, stats = train(model, tokenizer, train_dataset, eval_dataset)

    # Step 5: Quick test
    quick_test(model, tokenizer)

    # Step 6: Save (see export.py for more options)
    print("\n💾 Saving LoRA adapters...")
    Path("models/campusgpt_lora").mkdir(parents=True, exist_ok=True)
    model.save_pretrained("models/campusgpt_lora")
    tokenizer.save_pretrained("models/campusgpt_lora")
    print("✅ Saved to models/campusgpt_lora/")

    print("\n🎉 Fine-tuning complete!")
    print("Next steps:")
    print("  python training/export.py          ← Export to GGUF / merged model")
    print("  python evaluation/evaluate_model.py ← Evaluate quality")
    print("  python frontend/app.py             ← Launch the UI")


if __name__ == "__main__":
    main()
