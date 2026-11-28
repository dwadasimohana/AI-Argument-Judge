import json
import re
from typing import List, Dict
import torch
from transformers import pipeline

toxicity_classifier = pipeline(
    "text-classification",
    model="unitary/toxic-bert",
    top_k=None
)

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
    """Layer 2: Combines NLP toxicity signals with Qwen2.5 context reasoning."""
    nlp_breakdown = classify_messages(conversation)
    max_toxicity = max((m["toxicity_score"] for m in nlp_breakdown), default=0.0)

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
                "in the style of 'Am I the A-hole?' (AITA). Messages may be in English or Tenglish "
                "(Telugu + English, e.g., 'ha adhe anukunta' = 'yeah I think so', 'naku masthu nachindhi' = 'I really liked it'). "
                "IMPORTANT: If the conversation is friendly, polite, complimenting, or has no real hostility/insults "
                "(especially when all Toxicity scores are under 0.45), you MUST choose \"NAH\" and set \"primary_instigator\" to \"None\". "
                "Respond ONLY with valid JSON containing keys: "
                "\"verdict\" (one of \"NTA\", \"YTA\", \"ESH\", \"NAH\"), "
                "\"primary_instigator\" (speaker name or \"None\"), "
                "\"reasoning\" (2-3 clear sentences), and "
                "\"communication_tips\" (list of 2 short tips)."
            )
        },
        {
            "role": "user",
            "content": f"Max toxicity in chat: {max_toxicity}\n\nAnnotated Transcript:\n{transcript}"
        }
    ]

    output = judge_llm(messages, max_new_tokens=300, temperature=0.2, do_sample=True)
    raw_reply = output[0]["generated_text"][-1]["content"].strip()

    json_match = re.search(r"\{.*\}", raw_reply, re.DOTALL)
    if json_match:
        try:
            verdict_data = json.loads(json_match.group(0))
        except json.JSONDecodeError:
            verdict_data = {"verdict": "NAH", "primary_instigator": "None", "reasoning": raw_reply, "communication_tips": []}
    else:
        verdict_data = {"verdict": "NAH", "primary_instigator": "None", "reasoning": raw_reply, "communication_tips": []}

    # Guardrail: prevent false YTA/NTA accusations when zero toxic language is detected
    if max_toxicity < 0.45 and verdict_data.get("verdict") in {"YTA", "NTA", "ESH"}:
        verdict_data["verdict"] = "NAH"
        verdict_data["primary_instigator"] = "None"

    return {
        "nlp_analysis": nlp_breakdown,
        "judge_verdict": verdict_data
    }
