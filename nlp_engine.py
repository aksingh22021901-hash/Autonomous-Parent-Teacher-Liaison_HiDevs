import os
import json
import time
from google import genai
from pydantic import BaseModel

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

class IntentAnalysis(BaseModel):
    intent: str
    sentiment: str
    confidence: float
    summary: str

def _call_with_retry(prompt: str, config: dict = None, retries: int = 4):
    models_to_try = [
        "gemini-3-flash-preview",
        "gemini-2.5-pro",
        "gemini-2.5-flash-preview-05-20",
        "gemini-2.0-flash-001",
    ]
    try:
        for m in client.models.list():
            name = getattr(m, "name", "").replace("models/", "")
            if "gemini" in name.lower() and "embedding" not in name.lower() and name not in models_to_try:
                models_to_try.insert(0, name)
    except Exception:
        pass

    last_err = None
    for model_name in models_to_try[:8]:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config
            )
        except Exception as e:
            last_err = e
            if any(k in str(e).lower() for k in ["503", "429", "404", "not found", "quota", "unsupported"]):
                time.sleep(0.8)
                continue
            raise e
    raise RuntimeError(f"All Gemini models failed: {last_err}")

def analyze_parent_message(message: str) -> dict:
    prompt = f"""
    Analyze this parent message sent to a school teacher.
    Classify intent into one of: [attendance_check, grade_inquiry, meeting_request, general_update, urgent_issue].
    Detect sentiment: [positive, neutral, concerned, angry].
    Provide a confidence score between 0.0 and 1.0.
    Message: "{message}"
    """
    response = _call_with_retry(
        prompt=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": IntentAnalysis,
        }
    )
    return json.loads(response.text)

def generate_liaison_reply(student_data: dict, parent_msg: str, action_taken: str) -> str:
    prompt = f"""
    You are an empathetic, accurate Autonomous Parent-Teacher Liaison.
    Student Info: {json.dumps(student_data)}
    Parent Message: "{parent_msg}"
    System Decision: {action_taken}

    Write a clear, polite, factual response to the parent based ONLY on the student info provided. Do not hallucinate data.
    """
    response = _call_with_retry(prompt=prompt)
    return response.text.strip()

def generate_parent_guidance(child_data: dict) -> dict:
    prompt = f"""You are an expert Indian school academic counselor and child mentor.
Analyze this child's academic & behavioral details and guide the parents clearly in simple, warm Hinglish/English:
{json.dumps(child_data)}
Return ONLY valid JSON with exact keys:
- "overall_status": short verdict (e.g., "Good Progress with Minor Focus Needed" or "Needs Immediate Attention")
- "what_is_right": list of 3 specific strengths / good habits
- "what_is_wrong": list of 3 specific academic risks, weak areas, or bad habits
- "parent_action_plan": list of 3 practical daily steps parents should take at home
- "teacher_discussion_points": list of 2 questions parents should ask the class teacher"""
    res = _call_with_retry(prompt=prompt, config={"response_mime_type": "application/json"})
    return json.loads(res.text)
