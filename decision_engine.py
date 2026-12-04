def decide_action(nlp_result: dict, student_data: dict) -> dict:
    intent = nlp_result["intent"]
    sentiment = nlp_result["sentiment"]
    confidence = nlp_result["confidence"]

    # Rule 1: Low confidence or angry/urgent -> Escalate to human teacher
    if confidence < 0.70 or sentiment == "angry" or intent == "urgent_issue":
        return {
            "action": "ESCALATE_TO_TEACHER",
            "priority": "HIGH",
            "auto_send": False,
            "reason": "Requires direct teacher intervention due to urgency or low NLP confidence."
        }

    # Rule 2: Attendance below 75% -> Trigger warning + meeting slot suggestion
    attendance_val = int(student_data["attendance"].replace("%", ""))
    if intent == "attendance_check" and attendance_val < 75:
        return {
            "action": "SEND_ATTENDANCE_ALERT_WITH_MEETING_LINK",
            "priority": "MEDIUM",
            "auto_send": True,
            "reason": "Attendance below 75% threshold."
        }

    # Rule 3: Standard automated update
    return {
        "action": "AUTO_REPLY_WITH_REPORT",
        "priority": "NORMAL",
        "auto_send": True,
        "reason": "Routine query resolved autonomously."
    }