import logging
from database.database_logic import Prediction
from backend.genai.llm_client import call_llm

logger = logging.getLogger(__name__)

def analyze_trends(user_id: int) -> dict:
    """
    Fetches the last 30 predictions for a user, groups them by emotion and week,
    detects anomalies, and generates an LLM summary.
    
    Args:
        user_id (int): The ID of the user.
        
    Returns:
        dict: A dictionary containing trend_data, anomalies, and summary.
    """
    logger.info(f"Analyzing emotion trends for user_id={user_id}")
    
    # 1. Fetch last 30 predictions from DB, ordered descending by timestamp
    preds = Prediction.query.filter_by(user_id=user_id).order_by(Prediction.timestamp.desc()).limit(30).all()
    
    if not preds:
        return {
            "trend_data": [],
            "anomalies": [],
            "summary": "No prediction history found. Start uploading files to see your cat's emotional trends!"
        }
        
    # Reverse to process chronologically
    preds = preds[::-1]
    
    # 2. Group and count by week and emotion
    # Key: (week_str, emotion)
    counts = {}
    for p in preds:
        if not p.timestamp:
            continue
        y, w, _ = p.timestamp.isocalendar()
        week_str = f"{y}-W{w:02d}"
        emotion = p.prediction_result.strip().capitalize()
        key = (week_str, emotion)
        counts[key] = counts.get(key, 0) + 1
        
    # Build trend_data format: [{"week": "2026-W20", "emotion": "Scared", "count": 4}, ...]
    trend_data = []
    for (week, emotion), count in counts.items():
        trend_data.append({
            "week": week,
            "emotion": emotion,
            "count": count
        })
        
    # Sort trend_data chronologically
    trend_data.sort(key=lambda x: (x["week"], x["emotion"]))
    
    # 3. Detect anomalies
    # Find all unique weeks present
    weeks = sorted(list(set(w for (w, _) in counts.keys())))
    anomalies = []
    
    if len(weeks) >= 2:
        current_week = weeks[-1]
        prior_weeks = weeks[:-1]
        
        # Find all unique emotions
        emotions = set(e for (_, e) in counts.keys())
        
        for emotion in emotions:
            current_count = counts.get((current_week, emotion), 0)
            if current_count > 0:
                # Count for this emotion in prior weeks
                prior_counts = [counts.get((w, emotion), 0) for w in prior_weeks]
                prior_avg = sum(prior_counts) / len(prior_weeks)
                
                # Check anomaly: current week count > 2x prior week average
                is_anomaly = False
                if prior_avg == 0:
                    # If prior average was 0, flag as anomaly if we see 2 or more occurrences this week
                    is_anomaly = current_count >= 2
                else:
                    is_anomaly = current_count > 2 * prior_avg
                    
                if is_anomaly:
                    anomalies.append({
                        "emotion": emotion,
                        "current_week": current_week,
                        "current_count": current_count,
                        "prior_average": round(prior_avg, 2)
                    })
                    
    # 4. Generate LLM narrative summary
    summary = None
    
    # Format trend information for the LLM
    trend_summary_lines = []
    for t in trend_data:
        trend_summary_lines.append(f"Week {t['week']}: {t['emotion']} detected {t['count']} time(s).")
    trend_str = "\n".join(trend_summary_lines)
    
    anomaly_lines = []
    for a in anomalies:
        anomaly_lines.append(f"Emotion '{a['emotion']}' spiked to {a['current_count']} times this week (prior average: {a['prior_average']}).")
    anomalies_str = "\n".join(anomaly_lines) if anomaly_lines else "No specific emotional spikes detected."
    
    system_prompt = (
        "You are a professional feline behaviorist. "
        "Your task is to summarize a cat's emotional trends over time for their owner. "
        "Follow the exact template above. Use markdown bold (**text**) for emphasis. "
        "No filler sentences. No paragraphs outside the template."
    )
    
    prompt = f"""
    Here is the recent emotional trend data for a cat:
    {trend_str}
    
    Detected spikes/anomalies:
    {anomalies_str}
    
    Please write the summary analyzing these trends, returning it in this EXACT format:

    ---
    ## 🐱 Emotional Summary

    **Dominant mood:** [emotion] ([count] times)
    **Positive detections:** [count] | **Negative detections:** [count]

    ---
    ## 📊 Key Insights

    • **[Emotion]** was detected **[n] times** — [one sentence what this means]
    • **[Emotion]** appeared **[n] times** — [one sentence what this means]
    [max 4 bullets, only emotions with count > 0]

    ---
    ## ⚠️ Anomalies
    [If anomalies exist]: • **[Emotion] spiked** this week ([n]x above normal) — monitor closely
    [If none]: No significant spikes detected this week.

    ---
    ## 💡 Recommendation
    [2 sentences max, specific and actionable, bold the key action]
    ---
    """
    
    try:
        summary = call_llm(prompt=prompt, system_prompt=system_prompt)
    except Exception as e:
        logger.error(f"Failed to generate LLM trend summary: {e}")
        summary = None
        
    return {
        "trend_data": trend_data,
        "anomalies": anomalies,
        "summary": summary
    }
