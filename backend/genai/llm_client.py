import os
import logging
import requests

logger = logging.getLogger(__name__)

def call_llm(prompt: str, system_prompt: str = None) -> str:
    """
    Call Groq LLM API using the requests library.
    
    Args:
        prompt (str): The user query/input for the LLM.
        system_prompt (str, optional): The system instructions for the LLM.
        
    Returns:
        str: The generated text response.
        
    Raises:
        ValueError: If LLM_API_KEY is not set.
        RuntimeError: If the API call fails or returns an error.
    """
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        logger.error("LLM_API_KEY environment variable is not set.")
        raise ValueError("LLM_API_KEY environment variable is not set")

    # Groq API endpoint
    url = "https://api.groq.com/openai/v1/chat/completions"
    
    # Free tier model default (llama-3.1-8b-instant is fast and supported)
    model = os.environ.get("LLM_MODEL", "llama-3.1-8b-instant")
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    
    if isinstance(prompt, list):
        messages.extend(prompt)
    else:
        messages.append({"role": "user", "content": prompt})
    
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 1024
    }
    
    try:
        logger.info(f"Sending request to Groq API using model: {model}")
        response = requests.post(url, json=payload, headers=headers, timeout=10)
        
        # Log response details if they are error states
        if response.status_code != 200:
            logger.error(f"Groq API returned error status {response.status_code}: {response.text}")
            
        response.raise_for_status()
        response_data = response.json()
        
        content = response_data["choices"][0]["message"]["content"]
        logger.info("Successfully received response from Groq API.")
        return content.strip()
        
    except requests.exceptions.RequestException as e:
        logger.error(f"Network error while communicating with Groq API: {e}")
        raise RuntimeError(f"Network error while communicating with Groq API: {e}")
    except (KeyError, IndexError) as e:
        logger.error(f"Unexpected response format from Groq API: {e}")
        raise RuntimeError(f"Unexpected response format from Groq API: {e}")
