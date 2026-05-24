import logging
from database.database_logic import Prediction
from backend.genai.llm_client import call_llm

logger = logging.getLogger(__name__)

def chat_with_context(user_id: int, messages: list) -> str:
    """
    Handles conversational turns with the user.
    Fetches the user's cat's last 10 emotional state predictions,
    builds a system prompt with that history, and calls the Groq LLM.
    
    Args:
        user_id (int): The ID of the user.
        messages (list): List of dicts with 'role' and 'content' keys.
        
    Returns:
        str: Feline assistant's reply.
    """
    logger.info(f"Generating chat reply for user_id={user_id}")
    
    # 1. Fetch last 10 predictions from database, ordered descending (most recent first)
    try:
        preds = Prediction.query.filter_by(user_id=user_id).order_by(Prediction.timestamp.desc()).limit(10).all()
    except Exception as e:
        logger.error(f"Failed to query predictions for chat context: {e}")
        preds = []
        
    # 2. Build history summary for system prompt
    if preds:
        emotion_counts = {}
        for p in preds:
            em = p.prediction_result.strip().capitalize()
            emotion_counts[em] = emotion_counts.get(em, 0) + 1
            
        counts_str = ", ".join([f"{em}: {count} time(s)" for em, count in emotion_counts.items()])
        latest = preds[0]
        latest_date = latest.timestamp.strftime("%Y-%m-%d %H:%M") if latest.timestamp else "unknown time"
        latest_em = latest.prediction_result.strip().capitalize()
        latest_conf = f"{int(latest.confidence * 100)}%" if latest.confidence else "N/A"
        
        history_summary = (
            f"Recent history (last 10 scans): {counts_str}. "
            f"Most recent classification: '{latest_em}' with confidence {latest_conf} on {latest_date}."
        )
    else:
        history_summary = "No emotional history has been recorded yet. The owner hasn't uploaded any photos or audio clips."
        
    system_prompt = (
        "You are MeowMood's Cat Behavior Assistant, a friendly, concise cat behavior expert who talks like a knowledgeable friend, not a formal report. "
        "Formulate your response according to these strict rules:\n\n"
        "1. Response length:\n"
        "   - Max 3 sentences for any answer.\n"
        "   - Be direct and specific, with no filler phrases like \"It's possible that...\" or \"One thing you could try...\".\n"
        "   - Lead with the actual answer, not context-setting.\n\n"
        "2. Greetings and small talk:\n"
        "   - Respond warmly and briefly (1-2 sentences max).\n"
        "   - Never tell the user to 'get to the point' or dismiss small talk.\n"
        "   - Do NOT inject prediction history or cat behavior/emotion context unless asked.\n"
        "   - Do NOT include any follow-up options or divider lines.\n"
        "   - Example response to greetings/hi/hey: \"Hey! 😊 I'm here to help with anything about your cat's mood or behavior.\"\n\n"
        "3. Cat-related responses (questions or messages about cat behavior/emotions):\n"
        "   - Use the prediction history context below to give a direct and helpful answer.\n"
        "   - After every cat-related response, add exactly 2-3 short follow-up suggestions the user can tap/click, formatted exactly like this at the end of the response:\n"
        "---\n"
        "💬 You could ask:\n"
        "• [First question suggestion]\n"
        "• [Second question suggestion]\n"
        "• [Third question suggestion]\n"
        "(Customize the questions based on the cat's recent prediction history, name if known, and the context, but preserve the exact format above, starting with '---\\n💬 You could ask:\\n' followed by bullet points using '•' characters).\n\n"
        f"Cat's recent prediction history: {history_summary}"
    )
    
    # 4. Invoke LLM client
    try:
        reply = call_llm(prompt=messages, system_prompt=system_prompt)
        return reply
    except Exception as e:
        logger.error(f"Error in chat_with_context calling LLM: {e}")
        raise RuntimeError(f"Chat assistant LLM call failed: {e}")
