"""
evaluation/evaluate_model.py
==============================
PHASE 5: Evaluation — How Good Is Your Fine-Tuned Model?

CONCEPT: WHY EVALUATE?
═══════════════════════════════════════════════════════════════════════════
Training loss decreasing doesn't mean your model is actually useful.
You need to measure REAL quality:
  - Does it give correct answers?
  - Does it stay on-topic?
  - Does it hallucinate?
  - Is it faster or slower than the base model?

EVALUATION METRICS USED:
═══════════════════════════════════════════════════════════════════════════

1. ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation)
   - Measures word overlap between generated and reference answers
   - ROUGE-L: longest common subsequence (order matters)
   - Range: 0–1 (1 = perfect match)
   - Good for: Measuring if key information is present
   - Limitation: Misses semantically equivalent phrasings

2. BLEU (Bilingual Evaluation Understudy)
   - Originally for machine translation
   - Measures n-gram precision (how many n-grams in the output appear in reference)
   - Range: 0–1
   - Limitation: Poor for long answers; prefers short precise outputs

3. BERTScore
   - Uses BERT embeddings to measure semantic similarity
   - Unlike ROUGE, understands synonyms and paraphrases
   - "tuition fees" ≈ "payment amount" → high BERTScore, low ROUGE
   - Range: 0–1 (F1 score of precision/recall in embedding space)
   - Best metric for conversational/descriptive answers

4. PERPLEXITY
   - Measures how surprised the model is by the text
   - Lower = model finds the text natural/familiar
   - Fine-tuned model should have lower perplexity on domain text
   - Formula: exp(-1/N × Σ log P(token_i))

5. LATENCY
   - Time to generate a response (seconds)
   - Important for production deployment

6. HALLUCINATION RATE
   - % of answers containing information NOT in the reference
   - We approximate this by checking if key facts from the reference
     are present in the generated answer
"""

import json
import time
from pathlib import Path
from typing import Optional

import torch


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION DATASET
# ══════════════════════════════════════════════════════════════════════════════

EVAL_QUESTIONS = [
    {
        "question": "What are the minimum entry requirements for Computer Science at MUST?",
        "reference": "UACE with at least 2 principal passes including Mathematics. UCE with at least 5 passes including Mathematics and English. Minimum aggregate of 15 points at A-Level.",
        "category": "admissions",
        "key_facts": ["2 principal passes", "Mathematics", "UCE", "15 points"],
    },
    {
        "question": "How much are tuition fees per semester for Computer Science?",
        "reference": "UGX 1,800,000 to 2,200,000 per semester for private sponsorship students.",
        "category": "fees",
        "key_facts": ["1,800,000", "2,200,000", "semester", "private"],
    },
    {
        "question": "What is the minimum attendance requirement?",
        "reference": "Students must attend at least 75% of all lectures for each course. Below 75% results in being barred from sitting the final exam.",
        "category": "policies",
        "key_facts": ["75%", "barred", "final exam"],
    },
    {
        "question": "What are the graduation requirements?",
        "reference": "Complete 120-135 credit units, minimum GPA of 2.0, submit and pass the final year project, complete 8-week industrial training, clear all fees and library dues.",
        "category": "graduation",
        "key_facts": ["120", "GPA", "2.0", "project", "industrial training"],
    },
    {
        "question": "What is First Class Honours?",
        "reference": "First Class Honours is the highest academic classification, awarded for a Cumulative GPA of 4.4 to 5.0.",
        "category": "graduation",
        "key_facts": ["4.4", "5.0", "highest", "First Class"],
    },
    {
        "question": "Can I defer my studies?",
        "reference": "Yes, deferment is allowed for medical reasons, financial hardship, pregnancy, family emergency. Maximum deferment is 2 consecutive semesters. Requires formal approval from the Academic Registrar.",
        "category": "policies",
        "key_facts": ["medical", "financial hardship", "2 consecutive", "Academic Registrar"],
    },
    {
        "question": "What programming languages are taught in Computer Science?",
        "reference": "Year 1: Python and C. Year 2: Java, SQL, JavaScript. Year 3: PHP, R or MATLAB. Year 4: Advanced Python, Kotlin/Swift for mobile.",
        "category": "courses",
        "key_facts": ["Python", "Java", "SQL", "JavaScript"],
    },
    {
        "question": "How many times can I retake a failed exam?",
        "reference": "Maximum 3 attempts per course. Failing a core course 3 times typically results in discontinuation. Supplementary exams available for scores 40-49%. Maximum grade for supplementary is 50%.",
        "category": "policies",
        "key_facts": ["3 attempts", "supplementary", "40-49", "50%"],
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# METRIC CALCULATORS
# ══════════════════════════════════════════════════════════════════════════════

def calculate_rouge(prediction: str, reference: str) -> dict:
    """
    Calculates ROUGE-1, ROUGE-2, and ROUGE-L scores.

    ROUGE-1: Unigram (single word) overlap
    ROUGE-2: Bigram (two-word phrase) overlap
    ROUGE-L: Longest common subsequence (captures order)
    """
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, prediction)
        return {
            "rouge1": round(scores["rouge1"].fmeasure, 4),
            "rouge2": round(scores["rouge2"].fmeasure, 4),
            "rougeL": round(scores["rougeL"].fmeasure, 4),
        }
    except ImportError:
        print("  ⚠️  rouge_score not installed. Run: pip install rouge-score")
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}


def calculate_bert_score(predictions: list, references: list) -> dict:
    """
    Calculates BERTScore for a batch of predictions vs references.

    BERTScore uses contextual embeddings (BERT) to measure semantic similarity.
    This is better than ROUGE for conversational text because it understands
    synonyms and paraphrases.

    For example:
        Prediction: "You need excellent grades"
        Reference: "You must achieve high marks"
        ROUGE: Low (few exact word matches)
        BERTScore: High (same semantic meaning)
    """
    try:
        from bert_score import score as bert_score_fn
        P, R, F1 = bert_score_fn(
            predictions,
            references,
            lang="en",
            model_type="distilbert-base-uncased",  # Fast, decent quality
            verbose=False,
        )
        return {
            "precision": round(P.mean().item(), 4),
            "recall": round(R.mean().item(), 4),
            "f1": round(F1.mean().item(), 4),
        }
    except ImportError:
        print("  ⚠️  bert_score not installed. Run: pip install bert-score")
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def calculate_hallucination_rate(predictions: list, eval_items: list) -> float:
    """
    Approximates hallucination rate by checking if key facts are present.

    This is a simplified metric. Production systems use NLI (Natural Language
    Inference) models to check factual consistency.

    Our approach: for each answer, check what % of key_facts are present.
    A "hallucination" is present if a key fact is completely absent but the
    answer mentions something plausible but wrong.

    Since we can't automatically detect wrong-but-plausible facts,
    we use key_fact RECALL as a proxy for non-hallucination:
    - High recall = model mentions the important facts → probably accurate
    - Low recall = model avoided or missed facts → may have made things up
    """
    total_recall = 0.0

    for prediction, item in zip(predictions, eval_items):
        key_facts = item.get("key_facts", [])
        if not key_facts:
            continue

        prediction_lower = prediction.lower()
        found = sum(1 for fact in key_facts if fact.lower() in prediction_lower)
        recall = found / len(key_facts)
        total_recall += recall

    # Return estimated hallucination rate = 1 - average recall
    avg_recall = total_recall / len(predictions) if predictions else 0
    hallucination_rate = 1.0 - avg_recall
    return round(hallucination_rate, 4)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def generate_answers(model_path: str, questions: list, model_label: str = "model") -> tuple:
    """
    Generates answers for all eval questions using the specified model.

    Returns:
        (answers, latencies) — lists of strings and seconds
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("⚠️  transformers not installed")
        return [], []

    print(f"\n🤖 Generating answers with {model_label}...")
    print(f"   Model: {model_path}")

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else "cpu",
    )
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    answers = []
    latencies = []

    system_prompt = "You are CampusGPT Uganda, a helpful university assistant."

    for i, question in enumerate(questions):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        # Format with chat template
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(input_text, return_tensors="pt").to(device)

        # Time the generation
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=300,
                temperature=0.3,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        latency = time.time() - start_time

        # Decode
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

        answers.append(answer.strip())
        latencies.append(round(latency, 2))

        print(f"  [{i+1}/{len(questions)}] Generated in {latency:.1f}s")

    # Clean up memory
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return answers, latencies


# ══════════════════════════════════════════════════════════════════════════════
# FULL EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_model(
    model_path: str,
    model_label: str = "CampusGPT Fine-tuned",
    eval_questions: list = None,
) -> dict:
    """
    Runs the complete evaluation suite for one model.
    """
    if eval_questions is None:
        eval_questions = EVAL_QUESTIONS

    questions = [q["question"] for q in eval_questions]
    references = [q["reference"] for q in eval_questions]

    # Generate answers
    answers, latencies = generate_answers(model_path, questions, model_label)

    if not answers:
        return {}

    # Calculate metrics
    print("\n📊 Calculating metrics...")

    # ROUGE scores (per question, then averaged)
    rouge_scores = [calculate_rouge(pred, ref) for pred, ref in zip(answers, references)]
    avg_rouge = {
        "rouge1": round(sum(s["rouge1"] for s in rouge_scores) / len(rouge_scores), 4),
        "rouge2": round(sum(s["rouge2"] for s in rouge_scores) / len(rouge_scores), 4),
        "rougeL": round(sum(s["rougeL"] for s in rouge_scores) / len(rouge_scores), 4),
    }

    # BERTScore
    bert_scores = calculate_bert_score(answers, references)

    # Hallucination rate
    hallucination_rate = calculate_hallucination_rate(answers, eval_questions)

    # Latency
    avg_latency = round(sum(latencies) / len(latencies), 2)

    results = {
        "model": model_label,
        "model_path": model_path,
        "num_questions": len(questions),
        "metrics": {
            "rouge1": avg_rouge["rouge1"],
            "rouge2": avg_rouge["rouge2"],
            "rougeL": avg_rouge["rougeL"],
            "bertscore_f1": bert_scores["f1"],
            "bertscore_precision": bert_scores["precision"],
            "bertscore_recall": bert_scores["recall"],
            "hallucination_rate": hallucination_rate,
            "avg_latency_seconds": avg_latency,
        },
        "per_question": [
            {
                "question": q,
                "answer": a,
                "reference": r,
                "rouge": rs,
                "latency": lt,
            }
            for q, a, r, rs, lt in zip(questions, answers, references, rouge_scores, latencies)
        ],
    }

    return results


def compare_models(base_model_path: str, finetuned_model_path: str):
    """
    Runs a side-by-side comparison: Base Model vs Fine-tuned Model.
    This is the key experiment that validates fine-tuning worked.
    """
    print("🔬 CampusGPT Model Evaluation")
    print("=" * 60)
    print("Comparing: Base Model vs Fine-tuned CampusGPT")
    print()

    # Evaluate base model
    base_results = evaluate_model(base_model_path, "Base Model (no fine-tuning)")

    # Evaluate fine-tuned model
    ft_results = evaluate_model(finetuned_model_path, "CampusGPT (fine-tuned)")

    if not base_results or not ft_results:
        print("❌ Evaluation failed — check model paths")
        return

    # ── Print comparison report ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("📊 EVALUATION REPORT")
    print("=" * 60)

    metrics = ["rouge1", "rouge2", "rougeL", "bertscore_f1", "hallucination_rate", "avg_latency_seconds"]
    better_is = {"hallucination_rate": "lower", "avg_latency_seconds": "lower"}  # Others: higher

    print(f"\n{'Metric':<25} {'Base Model':>15} {'Fine-tuned':>15} {'Change':>10}")
    print("-" * 65)

    for metric in metrics:
        base_val = base_results["metrics"][metric]
        ft_val = ft_results["metrics"][metric]
        change = ft_val - base_val

        direction = better_is.get(metric, "higher")
        if direction == "higher":
            indicator = "✅" if change > 0.01 else ("🔴" if change < -0.01 else "➡️")
        else:
            indicator = "✅" if change < -0.01 else ("🔴" if change > 0.01 else "➡️")

        print(f"{metric:<25} {base_val:>15.4f} {ft_val:>15.4f} {indicator} {change:>+.4f}")

    # ── Per-question breakdown ────────────────────────────────────────────────
    print("\n\n📝 PER-QUESTION BREAKDOWN")
    print("-" * 60)

    for i, (base_q, ft_q) in enumerate(zip(base_results["per_question"], ft_results["per_question"]), 1):
        print(f"\nQ{i}: {base_q['question'][:60]}...")
        print(f"  Base:      {base_q['answer'][:100]}...")
        print(f"  Fine-tuned: {ft_q['answer'][:100]}...")
        print(f"  ROUGE-L:    Base={base_q['rouge']['rougeL']:.3f} | Fine-tuned={ft_q['rouge']['rougeL']:.3f}")

    # ── Save report ───────────────────────────────────────────────────────────
    report = {
        "base_model": base_results,
        "finetuned_model": ft_results,
        "summary": {
            "rouge_improvement": round(ft_results["metrics"]["rougeL"] - base_results["metrics"]["rougeL"], 4),
            "bertscore_improvement": round(ft_results["metrics"]["bertscore_f1"] - base_results["metrics"]["bertscore_f1"], 4),
            "hallucination_reduction": round(base_results["metrics"]["hallucination_rate"] - ft_results["metrics"]["hallucination_rate"], 4),
        }
    }

    report_path = "evaluation/evaluation_report.json"
    Path("evaluation").mkdir(exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n\n✅ Full report saved to: {report_path}")

    # Print summary
    print("\n🎯 SUMMARY")
    print(f"  ROUGE-L improvement:        {report['summary']['rouge_improvement']:+.4f}")
    print(f"  BERTScore improvement:      {report['summary']['bertscore_improvement']:+.4f}")
    print(f"  Hallucination reduction:    {report['summary']['hallucination_reduction']:+.4f}")

    if report['summary']['rouge_improvement'] > 0 and report['summary']['bertscore_improvement'] > 0:
        print("\n  ✅ Fine-tuning improved the model! CampusGPT is better than the base model.")
    else:
        print("\n  ⚠️  Results are mixed. Consider more training epochs or more data.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3:
        base = sys.argv[1]
        finetuned = sys.argv[2]
        compare_models(base, finetuned)
    elif len(sys.argv) == 2:
        # Evaluate single model
        results = evaluate_model(sys.argv[1], "CampusGPT")
        if results:
            print(json.dumps(results["metrics"], indent=2))
    else:
        print("Usage:")
        print("  python evaluation/evaluate_model.py <base_model_path> <finetuned_model_path>")
        print("  python evaluation/evaluate_model.py <single_model_path>")
        print("\nExample:")
        print("  python evaluation/evaluate_model.py unsloth/Qwen2.5-3B-Instruct models/campusgpt_merged")
