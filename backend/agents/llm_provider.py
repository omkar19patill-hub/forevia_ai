import os
import re
import json
import requests
from typing import Any, List, Optional
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult, ChatGeneration

from pathlib import Path
load_dotenv()
for p in [
    Path(__file__).resolve().parent.parent / ".env",
    Path(__file__).resolve().parent.parent.parent / ".env",
    Path(__file__).resolve().parent.parent.parent.parent / ".env",
]:
    if p.exists():
        load_dotenv(dotenv_path=p, override=False)

MUMBAI_STATION_NAMES = [
    "Nalasopara Station", "Nalasopara", "Nallasopara", "Virar Station", "Virar",
    "Vasai Road Station", "Vasai Road", "Vasai", "Bhayandar Station", "Bhayandar",
    "Mira Road Station", "Mira Road", "Dahisar Station", "Dahisar",
    "Dadar Station", "Dadar", "Andheri Station", "Andheri", "Borivali Station", "Borivali",
    "Kurla Station", "Kurla", "Thane Station", "Thane", "Kalyan Station", "Kalyan",
    "CST", "CSMT", "CST / CSMT", "Churchgate", "Bandra Station", "Bandra",
    "Ghatkopar Station", "Ghatkopar", "Ghatkopar Metro", "Versova Metro",
    "BKC", "Bandra Kurla Complex", "Juhu Beach", "Marine Drive", "Girgaon Chowpatty",
    "Crawford Market", "Colaba Causeway", "Phoenix Palladium", "Phoenix Marketcity",
    "Siddhivinayak Temple", "Haji Ali", "Mount Mary Church", "Gateway of India",
    "Kandivali Station", "Kandivali", "Malad Station", "Malad", "Lower Parel",
    "Vashi Station", "Vashi", "Panvel Station", "Panvel", "Belapur"
]

def clean_key(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    val = val.strip()
    if not val or val.startswith("your_") or "key_here" in val:
        return None
    return val

def detect_llm_config():
    """Detect available LLM provider and credentials from environment."""
    openrouter_key = clean_key(os.getenv("OPENROUTER_API_KEY"))
    groq_key = clean_key(os.getenv("GROQ_API_KEY"))
    gemini_key = clean_key(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    generic_key = clean_key(os.getenv("API_KEY") or os.getenv("LLM_API_KEY"))

    # Generic key auto-resolution
    if generic_key and not (openrouter_key or groq_key or gemini_key):
        if generic_key.startswith("sk-or-"):
            openrouter_key = generic_key
        elif generic_key.startswith("gsk_"):
            groq_key = generic_key
        elif generic_key.startswith("AIza"):
            gemini_key = generic_key
        else:
            openrouter_key = generic_key

    if openrouter_key:
        return {
            "provider": "openrouter",
            "api_key": openrouter_key,
            "base_url": os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            "model": os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct"),
            "headers": {
                "Authorization": f"Bearer {openrouter_key}",
                "HTTP-Referer": "https://github.com/omkar19patill-hub/forevia_ai",
                "X-Title": "ForeVia AI"
            }
        }
    elif groq_key:
        return {
            "provider": "groq",
            "api_key": groq_key,
            "base_url": "https://api.groq.com/openai/v1",
            "model": os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            "headers": {
                "Authorization": f"Bearer {groq_key}"
            }
        }
    elif gemini_key:
        return {
            "provider": "gemini",
            "api_key": gemini_key,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "model": os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
            "headers": {
                "Authorization": f"Bearer {gemini_key}"
            }
        }
    return None

class UnifiedSmartChatModel(BaseChatModel):
    """
    Robust, production-grade ChatModel supporting OpenRouter, Groq, OpenAI, and Gemini
    with zero-dependency fallback for standalone operation without API keys.
    """
    temperature: float = 0.3
    max_tokens: int = 2048  # reasoning models spend this on hidden thinking before they answer

    def _generate_fallback(self, prompt_text: str) -> str:
        """Intelligent heuristic synthesizer when API key is missing or offline."""
        prompt_lower = prompt_text.lower()

        # 1. Parse Query JSON Prompt
        if "extract location details and user intent from the query" in prompt_lower or "formatexactlyasvalidjson" in prompt_lower.replace(" ", ""):
            # Extract query line
            query_match = re.search(r"Query:\s*(.+)", prompt_text, re.IGNORECASE)
            query_content = query_match.group(1).strip() if query_match else prompt_text

            # Detect location
            detected_loc = "Dadar Station"
            for candidate in MUMBAI_STATION_NAMES:
                if re.search(r"\b" + re.escape(candidate) + r"\b", query_content, re.IGNORECASE):
                    detected_loc = candidate if "Station" in candidate or candidate in ["BKC", "CST", "CSMT", "Juhu Beach", "Marine Drive"] else f"{candidate} Station"
                    break

            # Detect hour
            detected_hour = 18
            h_match = re.search(r"(\b\d{1,2})\s*(?::00)?\s*(am|pm)\b", query_content, re.IGNORECASE)
            if h_match:
                val = int(h_match.group(1))
                meridiem = h_match.group(2).lower()
                if meridiem == "pm" and val < 12:
                    val += 12
                elif meridiem == "am" and val == 12:
                    val = 0
                detected_hour = val
            else:
                h_digits = re.search(r"\bat\s*(\d{1,2})(?::00)?\b", query_content, re.IGNORECASE)
                if h_digits:
                    val = int(h_digits.group(1))
                    if 0 <= val <= 23:
                        detected_hour = val

            # Detect day type
            detected_day = 0
            if any(w in query_content.lower() for w in ["sunday", "saturday", "weekend"]):
                detected_day = 1

            # Detect intent
            intent = "predict"
            if any(w in query_content.lower() for w in ["best time", "when should i", "when to go", "safest time"]):
                intent = "best_time"
            elif any(w in query_content.lower() for w in ["compare", "versus", "vs", "which is better"]):
                intent = "compare"

            return json.dumps({
                "location": detected_loc,
                "hour": detected_hour,
                "day_type": detected_day,
                "intent": intent
            })

        # 2. Report AI Prompt
        if "unstructured crowd reports into structured alert data" in prompt_lower:
            text_match = re.search(r"User report:\s*['\"]?(.+?)['\"]?\s*Extract", prompt_text, re.DOTALL | re.IGNORECASE)
            rep_text = text_match.group(1).strip() if text_match else prompt_text

            loc = "Dadar Station"
            for candidate in MUMBAI_STATION_NAMES:
                if re.search(r"\b" + re.escape(candidate) + r"\b", rep_text, re.IGNORECASE):
                    loc = candidate
                    break

            is_crit = bool(re.search(r"stampede|crush|danger|halted|massive|huge|fire|chaos", rep_text, re.IGNORECASE))
            severity = "critical" if is_crit else "high"
            crowd = 92 if is_crit else 78

            return json.dumps({
                "location": loc,
                "mode": "Metro" if "metro" in loc.lower() else "Railway",
                "title": f"Overcrowding Alert — {loc}",
                "description": rep_text[:180],
                "severity": severity,
                "crowd": crowd
            })

        # 3. Event Mitigation Advisory
        if "event mitigation travel agent" in prompt_lower:
            loc_match = re.search(r"near\s+([^\.\n]+)", prompt_text, re.IGNORECASE)
            loc = loc_match.group(1).strip() if loc_match else "the venue"
            return f"Traffic police advisory: Avoid main arterial entry roads toward {loc}. Use suburban rail or metro connections and allow 25 minutes buffer time."

        # 4. Suggestions Node Prompt
        if "actionable suggestions" in prompt_lower or "recommender sub-agent" in prompt_lower:
            loc_match = re.search(r"recommendations on\s+([^,]+)", prompt_text, re.IGNORECASE)
            loc = loc_match.group(1).strip() if loc_match else "Mumbai transit"
            return (
                f"1️⃣ Off-Peak Transit Window: For {loc}, schedule travel between 11:30 AM – 3:30 PM or after 8:30 PM to bypass heavy platform crush loads.\n"
                f"2️⃣ Modal Interchanges: Utilize secondary skywalk corridors and alternate entrance gates to avoid footbridge choke points.\n"
                f"3️⃣ Bypass Routing: Consider parallel transit routes or slow local services if express lines indicate peak crowding."
            )

        # 5. Prediction Explanation / Reasons Node Prompt
        loc_match = re.search(r"Specifics for\s+([^:\(]+)", prompt_text, re.IGNORECASE)
        loc = loc_match.group(1).strip() if loc_match else "Mumbai Transit"
        return (
            f"🔴 Rush Hour Dynamics: Peak commuter flow concentrated during primary suburban transit corridors (ML Feature #2: Hour).\n"
            f"🟡 Station & Interchange Load: Busy interchange node with multi-directional transfer footfall (ML Features #6 & #7).\n"
            f"🟢 Temporal Workday Variance: Typical weekday office commuter movement pattern active across railway network (ML Features #3 & #4).\n"
            f"🔵 Local Network Synchronization: Spillover pressure aligned with adjacent suburban railway arterial lines.\n"
            f"🟣 Weather & Environmental Stability: Normal transit conditions without monsoon inundation disruption (ML Feature #8)."
        )

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None, **kwargs: Any) -> ChatResult:
        full_text = "\n".join([m.content for m in messages if isinstance(m.content, str)])
        cfg = detect_llm_config()

        if cfg:
            payload = []
            for m in messages:
                role = "user"
                if isinstance(m, SystemMessage):
                    role = "system"
                elif isinstance(m, AIMessage):
                    role = "assistant"
                payload.append({"role": role, "content": str(m.content)})

            body = {
                "model": cfg["model"],
                "messages": payload,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens
            }

            try:
                endpoint = f"{cfg['base_url'].rstrip('/')}/chat/completions"
                resp = requests.post(endpoint, json=body, headers=cfg["headers"], timeout=25)
                if resp.status_code == 200:
                    data = resp.json()
                    choice = data["choices"][0]
                    content = choice["message"].get("content")
                    if content and content.strip():
                        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content, response_metadata={"source": "llm"}))])
                    print(f"[LLM Warning] {cfg['provider']} returned empty content (model={data.get('model', cfg['model'])}, finish_reason={choice.get('finish_reason')}). Falling back to heuristics.")
                else:
                    detail = resp.text.replace(cfg["api_key"], "***")[:120]
                    print(f"[LLM Warning] {cfg['provider']} returned HTTP {resp.status_code}: {detail}. Falling back to heuristics.")
            except Exception as e:
                # Type only: requests puts the Authorization header in some error messages
                print(f"[LLM Warning] {type(e).__name__} calling {cfg['provider']}. Falling back to heuristics.")

        # Fallback to deterministic Mumbai intelligence engine
        fallback_content = self._generate_fallback(full_text)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=fallback_content, response_metadata={"source": "fallback"}))])

    @property
    def _llm_type(self) -> str:
        cfg = detect_llm_config()
        return cfg["provider"] if cfg else "mumbai-standalone-engine"

# Pre-instantiated shared LLM instance
llm = UnifiedSmartChatModel()
