import time
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from mock_db import STUDENTS
from nlp_engine import analyze_parent_message, generate_liaison_reply, generate_parent_guidance
from decision_engine import decide_action

app = FastAPI(title="Autonomous Parent-Teacher Liaison")
app.mount("/static", StaticFiles(directory="static"), name="static")

METRICS_LOG = {
    "total_requests": 0,
    "auto_resolved": 0,
    "escalated": 0,
    "response_times_ms": [],
    "confidence_scores": []
}

class ParentQuery(BaseModel):
    student_id: str
    message: str

class TeacherUpdate(BaseModel):
    student_id: str
    note: str

class ChildProfile(BaseModel):
    name: str
    grade: str
    attendance_pct: float
    subjects_marks: str
    habits_and_remarks: str
    parent_contact: str = "Parent"

@app.get("/")
def serve_frontend():
    return FileResponse("static/index.html")

@app.get("/students")
def list_students():
    return [{"id": k, "name": v.get("name", k), "grade": v.get("grade", "")} for k, v in STUDENTS.items()]

@app.post("/analyze-child")
def analyze_child_profile(payload: ChildProfile):
    new_id = f"STU{101 + len(STUDENTS)}"
    STUDENTS[new_id] = {
        "name": payload.name,
        "grade": payload.grade,
        "attendance": f"{payload.attendance_pct}%",
        "grades": payload.subjects_marks,
        "teacher_note": payload.habits_and_remarks,
        "parent_contact": payload.parent_contact
    }
    try:
        guidance = generate_parent_guidance(payload.model_dump())
    except Exception as e:
        att_ok = payload.attendance_pct >= 75
        guidance = {
            "overall_status": f"{'Steady Progress' if att_ok else 'Attention Needed — Low Attendance'} ({payload.name})",
            "what_is_right": [
                f"Active parental monitoring for {payload.name} ({payload.grade}).",
                f"Attendance is {payload.attendance_pct}% — {'above the 75% safe threshold.' if att_ok else 'tracked early so it can be recovered.'}",
                f"Subject performance recorded: {payload.subjects_marks}."
            ],
            "what_is_wrong": [
                f"Attendance risk: {payload.attendance_pct}% is below 75% minimum requirement." if not att_ok else "Irregular daily revision can cause last-minute exam stress.",
                f"Behavioral / habit concern noted: {payload.habits_and_remarks or 'Needs structured daily routine.'}",
                "Lack of daily structured practice and screen-time balance can widen subject gaps before finals."
            ],
            "parent_action_plan": [
                "Set a fixed 2-hour distraction-free evening study slot with mobile phone kept in another room.",
                "Break weak subjects into 30-minute daily practice blocks instead of studying only before exams.",
                "Review weekly classwork every Sunday for 15 minutes with your child."
            ],
            "teacher_discussion_points": [
                f"Which specific topics in {payload.subjects_marks} need immediate extra practice?",
                "How is classroom focus and peer interaction during core lectures?"
            ]
        }
    return {"student_id": new_id, "student": STUDENTS[new_id], "guidance": guidance}

@app.post("/parent-query")
def handle_parent_query(payload: ParentQuery):
    start_time = time.perf_counter()
    student = STUDENTS.get(payload.student_id)
    if not student:
        raise HTTPException(status_code=404, detail="Student ID not found")
    try:
        nlp_result = analyze_parent_message(payload.message)
        decision = decide_action(nlp_result, student)
        reply_text = generate_liaison_reply(student, payload.message, decision["action"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI Engine Error: {str(e)}")

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    METRICS_LOG["total_requests"] += 1
    METRICS_LOG["response_times_ms"].append(elapsed_ms)
    METRICS_LOG["confidence_scores"].append(nlp_result["confidence"])
    if decision["auto_send"]:
        METRICS_LOG["auto_resolved"] += 1
    else:
        METRICS_LOG["escalated"] += 1

    return {
        "student": student["name"],
        "nlp_analysis": nlp_result,
        "decision": decision,
        "liaison_response": reply_text,
        "timeliness_ms": elapsed_ms
    }

@app.post("/teacher-broadcast")
def broadcast_student_update(update: TeacherUpdate):
    student = STUDENTS.get(update.student_id)
    if not student:
        raise HTTPException(status_code=404, detail="Student ID not found")
    student["teacher_note"] = update.note
    try:
        proactive_msg = generate_liaison_reply(student, "Send proactive teacher update to parent", "PROACTIVE_UPDATE")
    except Exception as e:
        proactive_msg = f"Dear {student.get('parent_contact', 'Parent')}, here is an update regarding {student['name']} ({student['grade']}): {update.note}"
    return {
        "status": "dispatched",
        "recipient": student.get("parent_contact", "Parent"),
        "message": proactive_msg
    }

@app.get("/metrics")
def get_evaluation_metrics():
    total = METRICS_LOG["total_requests"]
    avg_latency = round(sum(METRICS_LOG["response_times_ms"]) / total, 2) if total else 0
    avg_confidence = round(sum(METRICS_LOG["confidence_scores"]) / total, 3) if total else 0
    return {
        "total_interactions": total,
        "automation_rate_percent": round((METRICS_LOG["auto_resolved"] / total) * 100, 1) if total else 0,
        "avg_nlp_confidence_accuracy": avg_confidence,
        "avg_communication_timeliness_ms": avg_latency
    }

