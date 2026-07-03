"""
deployment/huggingface/push_to_hub.py
=======================================
Upload CampusGPT to HuggingFace Hub

CONCEPT: THE HUGGINGFACE HUB
═══════════════════════════════════════════════════════════════════════════
HuggingFace Hub is the world's largest repository for AI models, datasets,
and demos. Think: GitHub for AI.

Why upload your model?
  1. Share it with the African AI community
  2. Access it from anywhere (Colab, servers, apps)
  3. Run it as a free Gradio demo on HuggingFace Spaces
  4. Version control for your model
  5. Collaborate with other researchers

WHAT GETS UPLOADED:
  LoRA only:     ~10-100 MB (adapter weights + config)
  Merged 16-bit: ~6-16 GB (full model)
  GGUF:          ~2-4 GB (quantised model for llama.cpp)

SETUP (one-time):
  1. Create account: https://huggingface.co
  2. Get token: https://huggingface.co/settings/tokens
  3. Run: huggingface-cli login
  OR set environment variable: export HF_TOKEN=hf_your_token_here
"""

import os
import json
from pathlib import Path

try:
    from huggingface_hub import HfApi, create_repo, upload_folder, upload_file
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("❌ huggingface_hub not installed: pip install huggingface-hub")

try:
    from unsloth import FastLanguageModel
    UNSLOTH_AVAILABLE = True
except ImportError:
    UNSLOTH_AVAILABLE = False


def get_hf_token() -> str:
    """Gets HuggingFace token from environment or prompts user."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        token = input("Enter your HuggingFace token (from huggingface.co/settings/tokens): ").strip()
    return token


def create_model_card(
    repo_id: str,
    base_model: str,
    dataset_description: str = "Custom university Q&A dataset for Ugandan universities",
) -> str:
    """
    Creates a HuggingFace Model Card (README.md) for the model.

    CONCEPT: Model Cards
        A Model Card is documentation for your model — like a README.
        It describes:
        - What the model does
        - How it was trained
        - How to use it
        - Limitations and biases
        - Evaluation results

        HuggingFace requires model cards for models to appear in search.
        Good model cards increase adoption and trust.
    """
    card = f"""---
language:
- en
- lug
license: apache-2.0
tags:
- unsloth
- qlora
- lora
- uganda
- university
- education
- african-ai
base_model: {base_model}
datasets:
- custom
pipeline_tag: text-generation
---

# CampusGPT Uganda 🎓

An AI-powered university assistant fine-tuned for Ugandan universities.

## Model Description

CampusGPT Uganda is a fine-tuned language model trained to assist students,
applicants, and staff at Ugandan universities. It answers questions about:

- 🎓 **Admissions** — entry requirements, application process, deadlines
- 💰 **Fees** — tuition, payment schedules, scholarships
- 📚 **Courses** — curriculum, programming languages, electives
- 📋 **Policies** — attendance, academic misconduct, deferment
- 🏠 **Hostel** — accommodation, rules, application process
- 🏆 **Graduation** — requirements, classifications, ceremony

## Training Details

| Parameter | Value |
|-----------|-------|
| Base Model | {base_model} |
| Method | QLoRA (4-bit) |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| Training examples | ~3,100 |
| Epochs | 3 |
| Framework | Unsloth + TRL |

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained(
    "{repo_id}",
    torch_dtype=torch.float16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("{repo_id}")

messages = [
    {{"role": "system", "content": "You are CampusGPT Uganda, a university assistant."}},
    {{"role": "user", "content": "What are the admission requirements for Computer Science?"}}
]

inputs = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True)
outputs = model.generate(inputs, max_new_tokens=300, temperature=0.3)
print(tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True))
```

## With Ollama (local deployment)

```bash
ollama pull {repo_id}
ollama run {repo_id}
```

## Limitations

- Trained primarily on data for Ugandan public universities (MUST, Makerere, etc.)
- May not have specific information about private universities
- University policies change annually — always verify with the official institution
- Not a substitute for official university advice

## Citation

```bibtex
@misc{{campusgpt2024,
  title={{CampusGPT Uganda: AI University Assistant}},
  author={{Joseph Ssemuli}},
  year={{2024}},
  institution={{Mbarara University of Science and Technology}}
}}
```

Built with ❤️ using [Unsloth](https://github.com/unslothai/unsloth) | 🇺🇬 Made for Uganda
"""
    return card


def push_lora_to_hub(
    lora_path: str,
    repo_id: str,
    token: str,
    base_model: str = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
):
    """
    Pushes the LoRA adapter weights to HuggingFace Hub.

    This is the lightest upload option — only the adapter files.
    Users will need the base model + your adapter.

    repo_id format: "username/model-name"
    Example: "SsemuliJoseph/campusgpt-uganda-lora"
    """
    if not HF_AVAILABLE:
        return

    api = HfApi(token=token)

    # Create repo if it doesn't exist
    print(f"📁 Creating repository: {repo_id}")
    try:
        create_repo(repo_id=repo_id, token=token, private=False, exist_ok=True)
        print(f"✅ Repository ready: https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"⚠️  Repo creation: {e}")

    # Write model card
    card = create_model_card(repo_id, base_model)
    card_path = Path(lora_path) / "README.md"
    with open(card_path, "w") as f:
        f.write(card)

    # Upload all files
    print(f"☁️  Uploading LoRA adapter to {repo_id}...")
    upload_folder(
        folder_path=lora_path,
        repo_id=repo_id,
        token=token,
        commit_message="Upload CampusGPT Uganda LoRA adapter",
        ignore_patterns=["*.py", "__pycache__", "*.log"],
    )

    print(f"✅ LoRA adapter uploaded!")
    print(f"   View at: https://huggingface.co/{repo_id}")


def push_merged_to_hub(
    model,
    tokenizer,
    repo_id: str,
    token: str,
):
    """
    Pushes the merged (full) model using Unsloth's optimised upload.

    CONCEPT: Sharded uploads
        Large models are split into multiple files (shards) for upload.
        HuggingFace Hub reassembles them when loading.
        Unsloth handles sharding automatically.
    """
    if not UNSLOTH_AVAILABLE:
        print("❌ Unsloth required for merged upload")
        return

    print(f"☁️  Uploading merged model to {repo_id}...")
    print("   This uploads the complete merged model in float16.")
    print("   File size: ~6-16 GB depending on model size.")

    model.push_to_hub_merged(
        repo_id,
        tokenizer,
        save_method="merged_16bit",
        token=token,
        commit_message="Upload CampusGPT Uganda merged model",
    )
    print(f"✅ Merged model uploaded: https://huggingface.co/{repo_id}")


def push_gguf_to_hub(
    model,
    tokenizer,
    repo_id: str,
    token: str,
    quantisation: str = "q4_k_m",
):
    """
    Pushes GGUF files to HuggingFace Hub.

    CONCEPT: Sharing GGUF models
        When you share GGUF on HuggingFace, anyone can:
        1. Pull it with Ollama: ollama pull username/modelname
        2. Run it in LM Studio (no-code local LLM app)
        3. Use it with llama.cpp directly
        This is the most community-friendly sharing format.
    """
    if not UNSLOTH_AVAILABLE:
        print("❌ Unsloth required for GGUF upload")
        return

    print(f"☁️  Uploading GGUF model ({quantisation}) to {repo_id}...")

    model.push_to_hub_gguf(
        repo_id,
        tokenizer,
        quantization_method=quantisation,
        token=token,
        commit_message=f"Upload CampusGPT Uganda GGUF ({quantisation})",
    )
    print(f"✅ GGUF model uploaded: https://huggingface.co/{repo_id}")


def create_hf_space(
    repo_id: str,
    token: str,
    gradio_app_path: str = "frontend/app.py",
):
    """
    Creates a HuggingFace Space to host the Gradio demo.

    CONCEPT: HuggingFace Spaces
        Spaces are free hosting for ML demos built with Gradio or Streamlit.
        Your CampusGPT demo becomes publicly accessible at:
        https://huggingface.co/spaces/{repo_id}

        Free tier: 2 CPU cores, 16 GB RAM (no GPU — demo mode only)
        Paid tier: T4/A10G GPU available (~$0.60-$3.15/hour)

    Note: For the full fine-tuned model, you need a GPU Space.
          For demo mode (no model), the free CPU tier is enough.
    """
    if not HF_AVAILABLE:
        return

    api = HfApi(token=token)
    space_repo = f"{repo_id}-demo"

    print(f"🌐 Creating HuggingFace Space: {space_repo}")

    try:
        create_repo(
            repo_id=space_repo,
            token=token,
            repo_type="space",
            space_sdk="gradio",
            private=False,
            exist_ok=True,
        )
    except Exception as e:
        print(f"⚠️  Space creation: {e}")

    # Upload the Gradio app
    if Path(gradio_app_path).exists():
        upload_file(
            path_or_fileobj=gradio_app_path,
            path_in_repo="app.py",
            repo_id=space_repo,
            repo_type="space",
            token=token,
        )
        print(f"✅ Space created: https://huggingface.co/spaces/{space_repo}")
    else:
        print(f"⚠️  Gradio app not found at {gradio_app_path}")


def main():
    """
    Interactive upload wizard — guides you through the upload process.
    """
    print("☁️  CampusGPT Uganda — HuggingFace Hub Upload")
    print("=" * 50)

    if not HF_AVAILABLE:
        print("Install: pip install huggingface-hub")
        return

    # Get credentials
    token = get_hf_token()
    if not token:
        print("❌ No token provided. Get one at huggingface.co/settings/tokens")
        return

    # Get repo name
    username = input("Your HuggingFace username: ").strip()
    model_name = input("Model name [campusgpt-uganda]: ").strip() or "campusgpt-uganda"
    repo_id = f"{username}/{model_name}"

    print(f"\nRepository will be: https://huggingface.co/{repo_id}")
    print("\nWhat would you like to upload?")
    print("  1. LoRA adapter only (fast, ~50MB)")
    print("  2. Merged model in float16 (~6-16GB)")
    print("  3. GGUF model for Ollama (~2GB)")
    print("  4. All of the above")
    print("  5. Create a demo Space only")

    choice = input("\nEnter choice [1-5]: ").strip()

    lora_path = "models/campusgpt_lora"
    merged_path = "models/campusgpt_merged"

    if choice == "1" and Path(lora_path).exists():
        push_lora_to_hub(lora_path, repo_id, token)
    elif choice == "2":
        print("Load model first, then call push_merged_to_hub(model, tokenizer, repo_id, token)")
    elif choice == "3":
        print("Load model first, then call push_gguf_to_hub(model, tokenizer, repo_id, token)")
    elif choice == "4":
        if Path(lora_path).exists():
            push_lora_to_hub(lora_path, repo_id, token)
        print("For merged/GGUF upload, run: python training/export.py first, then use the push functions above.")
    elif choice == "5":
        create_hf_space(repo_id, token)
    else:
        print("Invalid choice or model path not found. Run training/finetune.py + training/export.py first.")


if __name__ == "__main__":
    main()
