from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL
import torch
from transformers import pipeline
import json

from sentence_transformers import CrossEncoder
import torch
import json
import numpy as np

# Global reference to avoid repeated memory loading
_local_ce_model = None

def get_local_ce_model():
    global _local_ce_model
    if _local_ce_model is None:
        try:
            print("Loading Local Cross-Encoder for Fact Checking...")
            # We use ms-marco-MiniLM-L-6-v2 because it is already cached locally from our Reranker, avoiding HuggingFace API/Gating errors!
            _local_ce_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        except Exception as e:
            print("Failed to load local Cross-Encoder:", e)
            _local_ce_model = "FAILED_TO_LOAD"
    return _local_ce_model

def check_hallucination_llm(context: str, answer: str):
    """
    Evaluates response using LLM-as-a-Judge via Groq.
    Returns: (confidence_score [float 0-1], reasoning [str])
    """
    if not GROQ_API_KEY:
        return 0.5, "Warning: GROQ_API_KEY is not set."
        
    client = Groq(api_key=GROQ_API_KEY)
    prompt = f"""
    You are an expert hallucination detector. Read the Context and the Answer below. 
    Does the Answer contain information that is NOT supported by the Context?
    
    Context:
    {context}
    
    Answer:
    {answer}
    
    Output a JSON object with two keys:
    "hallucination_score": a float between 0.0 (completely hallucinated/unsupported) and 1.0 (completely supported/factual).
    "reason": A brief string explaining your score.
    ONLY output valid JSON.
    """
    
    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": "You output JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(completion.choices[0].message.content)
        return float(result.get("hallucination_score", 0.0)), result.get("reason", "No reason provided")
    except Exception as e:
        return 0.0, f"Failed LLM evaluation: {e}"

def check_hallucination_cross_encoder(context: str, question: str, answer: str):
    """
    Evaluates response consistency using a Local Cross-Encoder model.
    """
    model = get_local_ce_model()
    if model == "FAILED_TO_LOAD":
        return 0.5, "Local Cross-Encoder failed to load."

    try:
        # Cross-encoders take pairs [context, answer] and return relevance logits predicting entailment.
        scores = model.predict([[context, answer]])
        
        # Apply sigmoid to scale logit (usually -10 to 10) smoothly bounded to [0, 1]
        raw_score = float(scores[0])
        confidence = 1 / (1 + np.exp(-raw_score))
        
        if confidence > 0.8:
            label = "SUPPORTED"
        elif confidence > 0.4:
            label = "NEUTRAL"
        else:
            label = "HALLUCINATION"
            
        return confidence, f"Local Cross-Encoder Classification: {label} (Model Confidence Score: {confidence:.2f})"
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return 0.0, f"Error running local Cross-Encoder: {e}"

def check_ensemble(context: str, question: str, answer: str):
    """
    Ensemble method that combines both approaches.
    """
    llm_score, llm_reason = check_hallucination_llm(context, answer)
    ce_score, ce_reason = check_hallucination_cross_encoder(context, question, answer)
    
    final_score = (llm_score + ce_score) / 2.0
    reasoning = f"**LLM Judge** ({llm_score*100:.1f}%): {llm_reason}\n\n**Local Cross-Encoder Validator** ({ce_score*100:.1f}%): {ce_reason}"
    
    return final_score, reasoning
