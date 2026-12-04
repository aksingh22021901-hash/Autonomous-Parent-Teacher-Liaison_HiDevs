import os
import time
import json
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class IntentAnalysis(BaseModel):
    intent: str
    sentiment: str
    confidence: float
    summary: str

def _call_with_retry(prompt: str, config: dict = None, retries: int = 3):
    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3-flash-preview"]
    for attempt in range(retries):
        model_name = models_to_try[attempt % len(models_to_try)]
        try:
            return client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config
            )
        except Exception as e:
            if "503" in str(e) or "429" in str(e):
                time.sleep(1.5)
                continue
            raise e
    raise RuntimeError("All model retries exhausted due to temporary high demand.")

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
