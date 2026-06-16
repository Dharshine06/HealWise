import json, re
from typing import Optional
import google.generativeai as genai
from app.config import settings

if settings.GEMINI_API_KEY:
    genai.configure(api_key=settings.GEMINI_API_KEY)

LANGUAGE_NAMES = {
    "en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil",
    "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi",
    "gu": "Gujarati", "bn": "Bengali",
}


def _clean_json(raw: str) -> str:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"```$", "", raw, flags=re.MULTILINE)
    return raw.strip()


def _safe_parse(raw: str) -> dict:
    try:
        return json.loads(_clean_json(raw))
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
    return {}


async def analyze_health(health_type: str, input_type: str, content: str,
                          language: str = "en", image_base64: Optional[str] = None) -> dict:
    lang = LANGUAGE_NAMES.get(language, "English")
    prompt = _build_mental_prompt(content, lang, input_type) if health_type == "mental" \
        else _build_physical_prompt(content, lang, input_type)

    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        parts = [prompt]
        if image_base64 and input_type == "image":
            parts = [{"mime_type": "image/jpeg", "data": image_base64}, prompt]
        response = model.generate_content(parts)
        return _normalise(_safe_parse(response.text), health_type)
    except Exception as e:
        return _fallback(health_type)


def _build_physical_prompt(content: str, lang: str, input_type: str) -> str:
    return f"""You are HealWise, an AI health assistant for semi-rural Indian users.
User {input_type} input: \"{content}\"

Respond ONLY with valid JSON (no markdown):
{{
  "condition": "string",
  "confidence": 0-100,
  "severity": "mild|moderate|severe",
  "description": "2-3 sentences in {lang}",
  "symptoms": ["up to 6 items"],
  "recommendations": ["4 items in {lang}"],
  "home_remedies": ["4 Ayurvedic/home items in {lang}"],
  "diet_suggestions": ["4 items in {lang}"],
  "feature_importance": {{"factor1": 0.0-1.0, "factor2": 0.0-1.0}},
  "warning": null or "urgent string",
  "gad7_score": null,
  "phq_score": null
}}
Set severity=severe for chest pain, stroke signs, breathing difficulty."""


def _build_mental_prompt(content: str, lang: str, input_type: str) -> str:
    return f"""You are HealWise, an empathetic AI mental health assistant for Indian users.
User {input_type} input: \"{content}\"

Respond ONLY with valid JSON (no markdown):
{{
  "condition": "string",
  "confidence": 0-100,
  "severity": "mild|moderate|severe",
  "description": "2-3 empathetic sentences in {lang}",
  "symptoms": ["up to 6 items"],
  "recommendations": ["4 items in {lang}"],
  "home_remedies": ["4 yoga/pranayama/herbal items in {lang}"],
  "diet_suggestions": ["4 mood-supportive items in {lang}"],
  "feature_importance": {{"factor1": 0.0-1.0, "factor2": 0.0-1.0}},
  "warning": null or "call iCall: 9152987821 if self-harm detected",
  "gad7_score": 0-21 or null,
  "phq_score": 0-27 or null
}}"""


def _normalise(d: dict, health_type: str) -> dict:
    severity = d.get("severity", "mild")
    if severity not in ("mild", "moderate", "severe"):
        severity = "mild"
    return {
        "condition": d.get("condition", "Unknown Condition"),
        "confidence": min(max(int(d.get("confidence", 70)), 0), 100),
        "severity": severity,
        "description": d.get("description", "Please consult a doctor."),
        "symptoms": d.get("symptoms", []) if isinstance(d.get("symptoms"), list) else [],
        "recommendations": d.get("recommendations", []) if isinstance(d.get("recommendations"), list) else [],
        "home_remedies": d.get("home_remedies", []) if isinstance(d.get("home_remedies"), list) else [],
        "diet_suggestions": d.get("diet_suggestions", []) if isinstance(d.get("diet_suggestions"), list) else [],
        "feature_importance": d.get("feature_importance", {}) if isinstance(d.get("feature_importance"), dict) else {},
        "warning": d.get("warning"),
        "gad7_score": d.get("gad7_score"),
        "phq_score": d.get("phq_score"),
    }


def _fallback(health_type: str) -> dict:
    if health_type == "mental":
        return {
            "condition": "Mild Stress / Anxiety", "confidence": 65, "severity": "mild",
            "description": "AI service unavailable. Based on common patterns, mild stress may be present.",
            "symptoms": ["Persistent worry", "Sleep issues", "Fatigue"],
            "recommendations": ["Deep breathing 10 mins daily", "Regular sleep schedule", "Talk to someone trusted", "Consider counselling"],
            "home_remedies": ["Ashwagandha tea", "Brahmi supplement", "Daily pranayama", "Warm tulsi milk"],
            "diet_suggestions": ["Omega-3 rich foods", "Reduce caffeine", "Magnesium-rich spinach/almonds", "8 glasses water"],
            "feature_importance": {"stress_level": 0.5, "sleep_quality": 0.3, "social_support": 0.2},
            "warning": None, "gad7_score": None, "phq_score": None,
        }
    return {
        "condition": "General Symptoms", "confidence": 65, "severity": "mild",
        "description": "AI service unavailable. Your symptoms may indicate a common condition. Please consult a doctor.",
        "symptoms": ["General discomfort", "Fatigue"],
        "recommendations": ["Rest and hydrate", "Monitor symptoms 48h", "See doctor if worsens", "Avoid self-medication"],
        "home_remedies": ["Tulsi tea with honey", "Ginger-honey water", "Steam inhalation", "Turmeric milk"],
        "diet_suggestions": ["Light meals (khichdi, dal)", "Amla / citrus for Vitamin C", "Warm soups", "Avoid oily food"],
        "feature_importance": {"symptom_severity": 0.5, "duration": 0.3, "hydration": 0.2},
        "warning": None, "gad7_score": None, "phq_score": None,
    }
