from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_home_page():
    res = client.get("/")
    assert res.status_code == 200

def test_list_students():
    res = client.get("/students")
    assert res.status_code == 200
    assert isinstance(res.json(), list)

def test_metrics_endpoint():
    res = client.get("/metrics")
    assert res.status_code == 200
    assert "total_interactions" in res.json()

def test_analyze_child():
    res = client.post("/analyze-child", json={
        "name": "Test Student",
        "grade": "Grade 10",
        "attendance_pct": 85.0,
        "subjects_marks": "Maths: 80/100, Science: 90/100",
        "habits_and_remarks": "Consistent daily study"
    })
    assert res.status_code == 200
    assert "guidance" in res.json()
