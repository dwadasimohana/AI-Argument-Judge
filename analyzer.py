import json
import re
from typing import List, Dict
import torch
from transformers import pipeline

# 1. Load Hugging Face toxicity classifier (no API key required)
toxicity_classifier = pipeline(
    "text-classification",
    model="unitary/toxic-bert",
    top_k=None
)

# 2. Load lightweight local Instruct LLM (no API key or HF token required)
device = 0 if torch.cuda.is_available() else -1
judge_llm = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    torch_dtype="auto",
    device=device
)

def classify_messages(conversation: List[Dict[str, str]]) -> List[Dict]:
    """Layer 1: Scores each message individually using toxic-bert."""
    analyzed_messages = []
    for turn in conversation:
        text = turn["message"]
        predictions = toxicity_classifier(text[:512])[0]
        
        toxicity_score = 0.0
        flags = []
        for pred in predictions:
            label = pred["label"]
            score = round(pred["score"], 3)
            if label == "toxic":
                toxicity_score = score
            elif score > 0.40:
                flags.append(f"{label}: {score}")
                
        analyzed_messages.append({
            "speaker": turn["speaker"],
            "message": text,
            "toxicity_score": toxicity_score,
            "flagged_behaviors": flags
        })
    return analyzed_messages

def generate_verdict(conversation: List[Dict[str, str]]) -> Dict:
    """Layer 2: Uses local Qwen2.5-1.5B-Instruct to judge the annotated conversation."""
    nlp_breakdown = classify_messages(conversation)

    annotated_lines = []
    for item in nlp_breakdown:
        flags_text = f" [Flags: {', '.join(item['flagged_behaviors'])}]" if item["flagged_behaviors"] else ""
        annotated_lines.append(
            f"{item['speaker']} (Toxicity={item['toxicity_score']}): {item['message']}{flags_text}"
        )
    transcript = "\n".join(annotated_lines)

    messages = [
        {
            "role": "system",
            "content": (
                "You are an impartial conflict-resolution judge evaluating a chat transcript "
                "in the style of 'Am I the A-hole?' (AITA). 'You' is the screenshot owner (right side). "
                "Respond ONLY with valid JSON containing keys: "
                "\"verdict\" (one of \"NTA\", \"YTA\", \"ESH\", \"NAH\"), "
                "\"primary_instigator\" (speaker name or \"None\"), "
                "\"reasoning\" (2-3 clear sentences explaining who is right or wrong), and "
                "\"communication_tips\" (list of 2 short advice strings)."
            )
        },
        {
            "role": "user",
            "content": f"Evaluate this annotated chat transcript and return JSON:\n\n{transcript}"
        }
    ]

    output = judge_llm(messages, max_new_tokens=300, temperature=0.2, do_sample=True)
    raw_reply = output[0]["generated_text"][-1]["content"].strip()

    # Extract JSON safely from the model output
    json_match = re.search(r"\{.*\}", raw_reply, re.DOTALL)
    if json_match:
        try:
            verdict_data = json.loads(json_match.group(0))
        except json.JSONDecodeError:
            verdict_data = {"verdict": "NAH", "primary_instigator": "None", "reasoning": raw_reply, "communication_tips": []}
    else:
        verdict_data = {"verdict": "NAH", "primary_instigator": "None", "reasoning": raw_reply, "communication_tips": []}

    return {
        "nlp_analysis": nlp_breakdown,
        "judge_verdict": verdict_data
    }
