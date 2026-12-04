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
    models_to_try = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-flash-latest"]
    try:
        live = [
            m.name.replace("models/", "")
            for m in client.models.list()
            if "generateContent" in (m.supported_actions or []) and "flash" in m.name.lower()
        ]
        for m in live:
            if m not in models_to_try:
                models_to_try.append(m)
    except Exception:
        pass

    last_err = None
    for model_name in models_to_try[:5]:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config
            )
        except Exception as e:
            last_err = e
            if any(k in str(e).lower() for k in ["503", "429", "404", "not found", "quota"]):
                time.sleep(1)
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
