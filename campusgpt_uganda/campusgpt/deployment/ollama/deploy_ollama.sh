#!/bin/bash
# deployment/ollama/deploy_ollama.sh
# ====================================
# Ollama Deployment Guide for CampusGPT Uganda
#
# CONCEPT: WHAT IS OLLAMA?
# ════════════════════════════════════════════════════════════════════════
# Ollama is a tool for running LLMs locally on your laptop or server.
# It wraps llama.cpp (the GGUF inference engine) with a clean CLI and
# REST API, making local LLM deployment as simple as:
#   ollama run campusgpt
#
# WHY OLLAMA FOR CAMPUSGPT?
# - Free to run (no GPU cloud costs)
# - Works offline (no internet needed after download)
# - Can run on a university server and serve many students
# - GGUF format is highly optimised for CPU inference
# - Provides a REST API compatible with OpenAI's format
#
# PREREQUISITES:
# 1. Run training/finetune.py to train the model
# 2. Run training/export.py to export GGUF file
# 3. Install Ollama: https://ollama.ai/download
# ════════════════════════════════════════════════════════════════════════

set -e  # Exit on any error

echo "🎓 CampusGPT Uganda — Ollama Deployment"
echo "========================================"

# ── Step 1: Check Ollama is installed ────────────────────────────────────────
echo ""
echo "Step 1: Checking Ollama installation..."
if ! command -v ollama &> /dev/null; then
    echo "❌ Ollama not found. Installing..."
    curl -fsSL https://ollama.ai/install.sh | sh
    echo "✅ Ollama installed"
else
    echo "✅ Ollama found: $(ollama --version)"
fi

# ── Step 2: Check GGUF file exists ───────────────────────────────────────────
echo ""
echo "Step 2: Checking GGUF model file..."
GGUF_DIR="models/campusgpt_gguf"
GGUF_FILE=$(find "$GGUF_DIR" -name "*.gguf" 2>/dev/null | head -1)

if [ -z "$GGUF_FILE" ]; then
    echo "❌ No GGUF file found in $GGUF_DIR"
    echo "   Run: python training/export.py"
    exit 1
fi

echo "✅ GGUF file found: $GGUF_FILE"
echo "   Size: $(du -h "$GGUF_FILE" | cut -f1)"

# ── Step 3: Create Modelfile ──────────────────────────────────────────────────
echo ""
echo "Step 3: Creating Ollama Modelfile..."

# CONCEPT: Modelfile
# An Ollama Modelfile is like a Dockerfile but for LLMs.
# It specifies:
#   FROM:        The base model file (GGUF)
#   SYSTEM:      The system prompt (sets the model's persona)
#   PARAMETER:   Inference parameters (temperature, context size, etc.)
#   TEMPLATE:    How to format chat messages (uses the model's chat template)

cat > deployment/ollama/Modelfile << 'MODELFILE_EOF'
# CampusGPT Uganda — Ollama Modelfile
# =====================================
# This file defines the CampusGPT model for Ollama deployment.

# CONCEPT: FROM directive
# Points to the GGUF file that Ollama will load.
# Replace the path with your actual GGUF file path.
FROM ./models/campusgpt_gguf/model-q4_k_m.gguf

# CONCEPT: SYSTEM directive
# Sets the default system prompt for every conversation.
# This is how Ollama knows the model should behave as a university assistant.
SYSTEM """You are CampusGPT Uganda, an AI-powered university assistant.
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
Always respond in clear, simple English."""

# CONCEPT: PARAMETER directives
# Control how the model generates text during inference.

# temperature: randomness of responses (0.1=factual, 0.9=creative)
PARAMETER temperature 0.3

# top_p: nucleus sampling — only sample from top 90% probability tokens
PARAMETER top_p 0.9

# top_k: only consider top 40 tokens at each step
PARAMETER top_k 40

# num_ctx: context window size (how many tokens the model can "see")
# Higher = more context but more memory. 4096 handles most conversations.
PARAMETER num_ctx 4096

# num_predict: maximum tokens to generate per response
PARAMETER num_predict 512

# repeat_penalty: penalises repetition (>1.0 reduces loops)
PARAMETER repeat_penalty 1.1

# CONCEPT: TEMPLATE directive
# Tells Ollama how to format messages for THIS specific model.
# This must match the chat template used during fine-tuning.
# For Qwen models, use the ChatML format:
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ range .Messages }}{{ if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
<|im_start|>assistant
{{ else }}<|im_end|>
{{ end }}{{ end }}"""

MODELFILE_EOF

echo "✅ Modelfile created: deployment/ollama/Modelfile"

# ── Step 4: Create the Ollama model ──────────────────────────────────────────
echo ""
echo "Step 4: Creating CampusGPT model in Ollama..."
echo "   (This copies and registers the GGUF file — may take a minute)"

# Update the Modelfile FROM path to use the actual GGUF file
ABSOLUTE_GGUF=$(realpath "$GGUF_FILE")
sed -i "s|./models/campusgpt_gguf/model-q4_k_m.gguf|$ABSOLUTE_GGUF|g" deployment/ollama/Modelfile

ollama create campusgpt -f deployment/ollama/Modelfile
echo "✅ Model 'campusgpt' created in Ollama"

# ── Step 5: Test the deployment ───────────────────────────────────────────────
echo ""
echo "Step 5: Testing CampusGPT..."
TEST_RESPONSE=$(ollama run campusgpt "What are the admission requirements for Computer Science?" --nowordwrap 2>&1)
echo "Test response:"
echo "$TEST_RESPONSE" | head -5
echo "..."

# ── Step 6: Show usage instructions ───────────────────────────────────────────
echo ""
echo "========================================"
echo "✅ CampusGPT is now deployed via Ollama!"
echo "========================================"
echo ""
echo "CLI Usage:"
echo "  ollama run campusgpt"
echo "  ollama run campusgpt 'What are the fees for Computer Science?'"
echo ""
echo "REST API Usage:"
echo "  Start server: ollama serve"
echo ""
echo "  Chat API (OpenAI-compatible):"
echo '  curl http://localhost:11434/v1/chat/completions \'
echo '    -H "Content-Type: application/json" \'
echo '    -d '"'"'{"model": "campusgpt", "messages": [{"role": "user", "content": "What are admission fees?"}]}'"'"
echo ""
echo "  Generate API:"
echo '  curl http://localhost:11434/api/generate \'
echo '    -d '"'"'{"model": "campusgpt", "prompt": "What are admission requirements?"}'"'"
echo ""
echo "Python client:"
echo "  pip install ollama"
echo "  python deployment/ollama/ollama_client.py"
echo ""
echo "List all models: ollama list"
echo "Remove model:    ollama rm campusgpt"
