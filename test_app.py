from fastapi.testclient import TestClient
from app import app, engine


def test_flow():
    client = TestClient(app)
    assert client.get("/").status_code == 200
    state = client.get("/api/state").json()
    data = {k: (v[0] if isinstance(v, list) else v) for k, l, v in state["fields"]}
    assert client.post("/api/run", json={}).status_code == 422
    result = client.post("/api/run", json=data).json()
    assert result["rows"] and result["title"]
    assert client.get("/api/state").json()["history"][0] == result
    assert TestClient(app).get("/api/state").json()["history"] == []
    print(result)


def test_scoring():
    assert engine.correct("14.464%", 0.14464)
    assert engine.correct("$1,000", 1000)
    assert not engine.correct("94 or 96", 94)
    assert not engine.correct("no answer", 0)


def test_prompt_changes():
    assert "example" in engine.prompt("q", "context", "example")
    assert "example" not in engine.prompt("q", "context")
