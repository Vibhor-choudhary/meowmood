import logging
from backend.genai.llm_client import call_llm

logger = logging.getLogger(__name__)

def generate_emotion_report(emotion: str, confidence: float, file_type: str, context: str = None) -> str:
    """
    Constructs a prompt and calls the LLM to generate a feline-specific
    emotion report advisory for the cat owner.
    
    Args:
        emotion (str): The predicted cat emotion (e.g. Angry, Happy, Sad, Scared, Surprised).
        confidence (float): The prediction confidence (decimal value or percentage).
        file_type (str): The input type, 'image' (facial) or 'audio' (vocal).
        context (str, optional): Additional text/metadata context if any.
        
    Returns:
        str: A 2-3 paragraph explanation advisory.
    """
    logger.info(f"Generating emotion report for emotion={emotion}, file_type={file_type}, confidence={confidence}")
    
    # Format confidence representation
    conf_str = ""
    if confidence is not None:
        if confidence <= 1.0:
            conf_str = f"{confidence * 100:.1f}%"
        else:
            conf_str = f"{confidence:.1f}%"
    else:
        conf_str = "unspecified"
        
    system_prompt = (
        "You are a professional feline behaviorist and veterinary advisor. "
        "Your role is to explain cat emotions to their owners based on AI predictions. "
        "Return the response in the exact structure requested, keeping it strictly under 80 words total. "
        "Do not write paragraphs, filler text, or repetitions. Bold key words only."
    )
    
    prompt = f"""
    The AI model analyzed a cat's {file_type} upload and detected the emotional state: {emotion} with a confidence score of {conf_str}.
    
    Provide an insight report explaining this state to the cat owner.
    Return this EXACT structure, max 80 words total:
    
    ---
    **What it means:** [1 sentence explaining this state — plain, direct]
    
    **Why it's happening:** [1 sentence explaining the most likely cause]
    
    **What to do:** [1 actionable sentence, bold the key action]
    ---
    """
    
    try:
        report = call_llm(prompt=prompt, system_prompt=system_prompt)
        return report
    except Exception as e:
        logger.error(f"Failed to generate emotion report: {e}")
        raise RuntimeError(f"Report generation failed: {e}")
