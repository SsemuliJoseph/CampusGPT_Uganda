"""
training/hyperparams.py
========================
CONCEPT 19: Hyperparameter Tuning — Finding the Best Training Settings

WHAT ARE HYPERPARAMETERS?
═══════════════════════════════════════════════════════════════════════════
Model parameters:    Weights learned during training (billions of numbers)
Hyperparameters:     Settings YOU choose BEFORE training begins

Poor hyperparameters → training diverges, overfits, or underfits.
Good hyperparameters → model learns correctly and generalises well.

This file:
  1. Explains every hyperparameter with intuition + Ugandan analogies
  2. Provides preset configurations for common hardware
  3. Implements a simple grid search
  4. Gives diagnostic tips for common problems
"""

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETER REFERENCE GUIDE
# ══════════════════════════════════════════════════════════════════════════════

HYPERPARAMETER_GUIDE = {

    # ── LoRA Hyperparameters ──────────────────────────────────────────────────

    "r (LoRA rank)": {
        "what_it_is": "The rank of the LoRA decomposition matrices A and B.",
        "intuition": (
            "Think of rank as how many 'subject areas' your adapter can specialise in. "
            "r=4: Can learn a few basic facts. "
            "r=16: Can learn a decent amount (recommended default). "
            "r=64: Can learn a lot but needs more memory. "
            "r=128: Can learn very complex patterns (risk of overfitting on small datasets)."
        ),
        "uganda_analogy": (
            "Like the number of notes you take during a lecture. "
            "Too few (r=4): You miss important information. "
            "Just right (r=16): You capture the key points. "
            "Too many (r=128): Your notes are so detailed you're just copying the textbook — "
            "you memorise the training data instead of learning general principles."
        ),
        "recommended": {
            "quick_test": 4,
            "standard": 16,
            "high_quality": 32,
            "max_quality": 64,
        },
        "effect_on_memory": "Higher r = more trainable parameters = more GPU memory",
        "effect_on_quality": "Higher r = more capacity = better quality (up to a point)",
    },

    "lora_alpha": {
        "what_it_is": "Scaling factor applied to LoRA updates: actual_scale = alpha / r",
        "intuition": (
            "Controls the 'strength' of the LoRA updates relative to the frozen weights. "
            "alpha=r (scale=1.0): Moderate updates. "
            "alpha=2r (scale=2.0): Stronger updates — learns faster but can destabilise. "
            "alpha=r/2 (scale=0.5): Gentle updates — safer for small datasets."
        ),
        "recommended": "Set alpha = 2 × r as a starting point (e.g., r=16 → alpha=32)",
        "common_values": [8, 16, 32, 64],
    },

    "lora_dropout": {
        "what_it_is": "Randomly zeroes out LoRA activations during training (regularisation).",
        "intuition": (
            "Prevents the adapter from memorising specific training examples. "
            "Like studying with random distractions — forces you to rely on understanding."
        ),
        "recommended": "0 for QLoRA (quantisation already regularises). Try 0.05 if overfitting.",
        "common_values": [0, 0.05, 0.1],
    },

    # ── Training Hyperparameters ──────────────────────────────────────────────

    "learning_rate": {
        "what_it_is": "How large each weight update step is.",
        "intuition": (
            "Too high: The model takes huge steps and overshoots the optimal weights. "
            "Training loss zigzags and may diverge (blow up). "
            "Too low: Steps are tiny — training takes forever or gets stuck. "
            "Just right: Steady decrease in training loss."
        ),
        "uganda_analogy": (
            "Like how big a step you take when walking to the library. "
            "Too big: You overshoot and end up in the wrong building. "
            "Too small: It takes all day to cross campus. "
            "Right size: You arrive efficiently."
        ),
        "recommended": {
            "conservative": 1e-4,
            "standard": 2e-4,
            "aggressive": 5e-4,
        },
        "warning": "If training loss suddenly spikes or goes to NaN, halve the learning rate.",
        "common_values": [1e-5, 5e-5, 1e-4, 2e-4, 5e-4],
    },

    "per_device_train_batch_size": {
        "what_it_is": "How many training examples are processed simultaneously on one GPU.",
        "intuition": (
            "Larger batches: More stable gradients (average of more examples). "
            "Smaller batches: Noisier gradients but faster iteration, sometimes better generalisation."
        ),
        "effect_on_memory": "Each +1 to batch size increases VRAM usage significantly.",
        "recommended_by_gpu": {
            "T4 (15GB) + 7B model": 1,
            "T4 (15GB) + 3B model": 2,
            "A100 (40GB) + 7B model": 4,
            "A100 (80GB) + 7B model": 8,
        },
    },

    "gradient_accumulation_steps": {
        "what_it_is": "Number of forward passes to accumulate gradients before one weight update.",
        "intuition": (
            "Simulates a larger batch size without the memory cost. "
            "effective_batch_size = batch_size × gradient_accumulation_steps"
        ),
        "example": (
            "batch_size=2, accumulation=8 → effective batch = 16. "
            "Same result as batch_size=16 with 8× less memory. "
            "Trade-off: Slower (8 forward passes per update instead of 1)."
        ),
        "recommended": "Set so that effective_batch_size = 16 or 32.",
    },

    "num_train_epochs": {
        "what_it_is": "How many times to loop through the entire training dataset.",
        "intuition": (
            "1 epoch: See each example once (may underfit). "
            "3 epochs: See each example 3 times (good default for ~3000 examples). "
            "10+ epochs: Risk of overfitting (model memorises training data)."
        ),
        "recommended_by_dataset_size": {
            "< 500 examples": "5–10 epochs",
            "500–5000 examples": "3–5 epochs",
            "5000–50000 examples": "1–3 epochs",
            "> 50000 examples": "1 epoch",
        },
    },

    "warmup_steps": {
        "what_it_is": "Gradually increases learning rate from 0 to target at training start.",
        "intuition": (
            "Without warmup: First batch makes a huge update with random LoRA weights. "
            "This can permanently corrupt the model's representations. "
            "With warmup: Learning rate starts tiny, grows slowly. "
            "Early updates are gentle and safe."
        ),
        "recommended": "5–10% of total training steps. E.g., 3100 examples ÷ 8 batch = 387 steps → warmup_steps = 20",
    },

    "lr_scheduler_type": {
        "what_it_is": "How the learning rate changes throughout training.",
        "options": {
            "cosine": "Starts at target LR, smoothly decreases to near-zero. RECOMMENDED.",
            "linear": "Linearly decreases to zero. Simple, decent.",
            "constant": "Never changes. Only use if you know what you're doing.",
            "cosine_with_restarts": "Cosine decay then restarts. Good for long training runs.",
        },
        "recommended": "cosine",
    },

    "weight_decay": {
        "what_it_is": "L2 regularisation — penalises very large weight values.",
        "intuition": "Prevents any single weight from dominating. Reduces overfitting.",
        "recommended": 0.01,
        "range": "0.0 (no regularisation) to 0.1 (strong regularisation)",
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# PRESET CONFIGURATIONS
# ══════════════════════════════════════════════════════════════════════════════

PRESETS = {

    "colab_t4_3b": {
        "description": "Google Colab T4 GPU (15GB) with a 3B parameter model",
        "hardware": "T4 15GB",
        "model": "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0},
        "training": {
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 4,   # Effective batch = 8
            "num_train_epochs": 3,
            "learning_rate": 2e-4,
            "warmup_steps": 20,
            "lr_scheduler_type": "cosine",
            "weight_decay": 0.01,
            "optim": "adamw_8bit",
            "fp16": True,
            "bf16": False,
        },
        "estimated_time": "45–90 minutes for 3100 examples",
        "estimated_vram": "~10 GB",
    },

    "colab_t4_7b": {
        "description": "Google Colab T4 GPU (15GB) with a 7–8B parameter model",
        "hardware": "T4 15GB",
        "model": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0},
        "training": {
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,   # Effective batch = 8
            "num_train_epochs": 3,
            "learning_rate": 2e-4,
            "warmup_steps": 20,
            "lr_scheduler_type": "cosine",
            "weight_decay": 0.01,
            "optim": "adamw_8bit",
            "fp16": True,
            "bf16": False,
        },
        "estimated_time": "2–4 hours for 3100 examples",
        "estimated_vram": "~14 GB",
    },

    "a100_40gb_7b": {
        "description": "A100 40GB GPU with a 7–8B model — faster training",
        "hardware": "A100 40GB",
        "model": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "lora": {"r": 32, "lora_alpha": 64, "lora_dropout": 0},
        "training": {
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 4,   # Effective batch = 16
            "num_train_epochs": 3,
            "learning_rate": 2e-4,
            "warmup_steps": 20,
            "lr_scheduler_type": "cosine",
            "weight_decay": 0.01,
            "optim": "adamw_8bit",
            "fp16": False,
            "bf16": True,
        },
        "estimated_time": "30–60 minutes for 3100 examples",
        "estimated_vram": "~25 GB",
    },

    "cpu_only_small": {
        "description": "CPU-only training (slow, use only for testing)",
        "hardware": "CPU",
        "model": "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
        "lora": {"r": 8, "lora_alpha": 16, "lora_dropout": 0},
        "training": {
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 4,
            "num_train_epochs": 1,
            "learning_rate": 2e-4,
            "warmup_steps": 5,
            "lr_scheduler_type": "cosine",
            "weight_decay": 0.01,
            "optim": "adamw_torch",   # 8-bit Adam requires CUDA
            "fp16": False,
            "bf16": False,
        },
        "estimated_time": "Several hours even for small dataset",
        "warning": "CPU training is very slow. Use Google Colab for real training.",
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC GUIDE
# ══════════════════════════════════════════════════════════════════════════════

DIAGNOSTICS = {
    "loss_explodes": {
        "symptom": "Training loss suddenly jumps to very high values or becomes NaN",
        "likely_cause": "Learning rate too high",
        "fixes": [
            "Halve the learning rate (e.g., 2e-4 → 1e-4)",
            "Add gradient clipping: max_grad_norm=1.0",
            "Increase warmup_steps",
            "Reduce lora_alpha",
        ],
    },
    "loss_not_decreasing": {
        "symptom": "Training loss stays flat or barely decreases after many steps",
        "likely_cause": "Learning rate too low or data quality issues",
        "fixes": [
            "Double the learning rate (e.g., 2e-4 → 4e-4)",
            "Check that chat template is applied correctly",
            "Verify dataset format matches what the model expects",
            "Try training for more epochs",
        ],
    },
    "overfitting": {
        "symptom": "Training loss decreases but validation loss increases",
        "likely_cause": "Model memorising training data (not enough data, too many epochs)",
        "fixes": [
            "Reduce num_train_epochs (e.g., 3 → 2)",
            "Increase dataset size (more examples)",
            "Add lora_dropout=0.05",
            "Increase weight_decay (e.g., 0.01 → 0.05)",
            "Reduce r (e.g., 16 → 8)",
        ],
    },
    "out_of_memory": {
        "symptom": "CUDA out of memory error",
        "fixes": [
            "Reduce per_device_train_batch_size to 1",
            "Reduce max_seq_length (e.g., 2048 → 1024)",
            "Reduce r (e.g., 16 → 8)",
            "Remove some target_modules (e.g., remove down_proj, up_proj)",
            "Use load_in_4bit=True if not already",
            "Enable use_gradient_checkpointing='unsloth'",
        ],
    },
    "slow_training": {
        "symptom": "Training is taking much longer than expected",
        "fixes": [
            "Enable Flash Attention 2 if on Ampere+ GPU (A100, RTX 3090+)",
            "Increase batch size if VRAM allows",
            "Use packing=True in SFTTrainer for short sequences",
            "Reduce max_seq_length to the actual max length in your data",
        ],
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# SIMPLE GRID SEARCH
# ══════════════════════════════════════════════════════════════════════════════

def grid_search_config(
    r_values: list = [8, 16, 32],
    lr_values: list = [1e-4, 2e-4, 5e-4],
    epochs_values: list = [2, 3],
) -> list:
    """
    Generates all combinations of hyperparameters for a grid search.

    CONCEPT: Grid Search
        Try all combinations of hyperparameter values and pick the best.
        Comprehensive but expensive (n_combinations × training_time).

    CONCEPT: Random Search (better for many hyperparameters)
        Instead of all combinations, randomly sample from the space.
        Often finds good settings in fewer trials than grid search.
        Use when you have 4+ hyperparameters to tune.

    CONCEPT: Bayesian Optimisation (best but most complex)
        Uses previous trial results to choose which combination to try next.
        Libraries: Optuna, Ray Tune, W&B Sweeps.
        For production hyperparameter tuning, use Optuna with W&B logging.

    Returns:
        List of config dicts to try, sorted by estimated training time
    """
    configs = []
    for r in r_values:
        for lr in lr_values:
            for epochs in epochs_values:
                config = {
                    "r": r,
                    "lora_alpha": r * 2,
                    "learning_rate": lr,
                    "num_train_epochs": epochs,
                    "per_device_train_batch_size": 2,
                    "gradient_accumulation_steps": 4,
                    "warmup_steps": 10,
                    "lr_scheduler_type": "cosine",
                    "weight_decay": 0.01,
                    # Estimated relative time (r=16, lr=2e-4, epochs=3 = 1.0)
                    "_estimated_time_factor": (r / 16) * (epochs / 3),
                }
                configs.append(config)

    # Sort by estimated training time (fastest first)
    configs.sort(key=lambda x: x["_estimated_time_factor"])

    print(f"Grid search: {len(configs)} configurations to try")
    print(f"Fastest: r={configs[0]['r']}, lr={configs[0]['learning_rate']}, epochs={configs[0]['num_train_epochs']}")
    print(f"Slowest: r={configs[-1]['r']}, lr={configs[-1]['learning_rate']}, epochs={configs[-1]['num_train_epochs']}")

    return configs


# ══════════════════════════════════════════════════════════════════════════════
# RECOMMEND CONFIG BASED ON HARDWARE
# ══════════════════════════════════════════════════════════════════════════════

def recommend_config() -> dict:
    """Detects available hardware and recommends the best preset."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_properties(0).name
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

            print(f"🖥️  Detected GPU: {gpu_name} ({vram_gb:.0f} GB VRAM)")

            if vram_gb >= 35:
                preset = "a100_40gb_7b"
            elif vram_gb >= 12:
                preset = "colab_t4_3b"   # Can also try colab_t4_7b
            else:
                preset = "colab_t4_3b"
        else:
            print("⚠️  No GPU detected. Using CPU preset (very slow).")
            preset = "cpu_only_small"
    except ImportError:
        preset = "colab_t4_3b"

    config = PRESETS[preset]
    print(f"\n✅ Recommended preset: {preset}")
    print(f"   {config['description']}")
    print(f"   Model: {config['model']}")
    print(f"   Estimated time: {config.get('estimated_time', 'unknown')}")
    print(f"   Estimated VRAM: {config.get('estimated_vram', 'unknown')}")

    return config


if __name__ == "__main__":
    print("🎓 CampusGPT — Hyperparameter Guide")
    print("=" * 50)

    # Show recommended config
    config = recommend_config()

    print("\n\n📚 KEY HYPERPARAMETER QUICK REFERENCE")
    print("-" * 50)
    for param, info in HYPERPARAMETER_GUIDE.items():
        print(f"\n{param}:")
        print(f"  {info['intuition'][:120]}...")

    print("\n\n🔧 DIAGNOSTIC GUIDE")
    print("-" * 50)
    for problem, diag in DIAGNOSTICS.items():
        print(f"\n⚠️  {problem.replace('_', ' ').upper()}")
        print(f"   Symptom: {diag['symptom']}")
        print(f"   Fix: {diag['fixes'][0]}")

    print("\n\n🔍 GRID SEARCH EXAMPLE")
    print("-" * 50)
    configs = grid_search_config(
        r_values=[8, 16],
        lr_values=[1e-4, 2e-4],
        epochs_values=[2, 3],
    )
    print(f"Would run {len(configs)} training experiments")
