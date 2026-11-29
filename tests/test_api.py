
"""Deterministic API and data tests. No live Groq requests are made here."""

import io
import json
import sys
import types
from pathlib import Path

# Keep unit tests runnable without installing the optional provider SDK.
try:
    import groq  # noqa: F401
except ModuleNotFoundError:
    groq_stub = types.ModuleType("groq")
    groq_stub.Groq = object
    sys.modules["groq"] = groq_stub

import pytest
from fastapi.testclient import TestClient

from app import main


client = TestClient(main.app)


class FakeDelta:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.delta = FakeDelta(content)


class FakeChunk:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


class FakeStreamCompletions:
    def create(self, **kwargs):
        assert kwargs["stream"] is True
        assert kwargs["model"]
        assert any(m["role"] == "system" for m in kwargs["messages"])
        return iter([
            FakeChunk("I built the portal."),
            FakeChunk(" It uses Flask.")
        ])


class FakeChat:
    def __init__(self):
        self.completions = FakeStreamCompletions()


class FakeGroq:
    def __init__(self):
        self.chat = FakeChat()


def test_health_endpoint_reports_loaded_projects(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["projects_loaded"] == 5
    assert body["llm_configured"] is True


def test_profile_endpoint_returns_public_profile_fields():
    response = client.get("/api/profile")

    assert response.status_code == 200
    body = response.json()
    assert body["name"] == main.PROFILE["name"]
    assert body["project_count"] == 5


def test_projects_endpoint_returns_five_distinct_projects():
    response = client.get("/api/projects")

    assert response.status_code == 200
    projects = response.json()
    assert len(projects) == 5

    names = [p["project_name"] for p in projects]
    assert len(set(names)) == 5
    assert "IP Check Portal" in names
    assert "Storage Validation Portal" in names
    assert "Storage Operations Portal" in names
    assert any("Cohesity" in name for name in names)
    assert any("Data Pipeline" in name for name in names)


def test_chat_rejects_empty_message():
    response = client.post("/api/chat", json={"message": ""})
    assert response.status_code == 422


def test_chat_rejects_message_over_limit():
    response = client.post("/api/chat", json={"message": "x" * 6001})
    assert response.status_code == 422


def test_chat_streams_with_mocked_provider(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(main, "groq_client", lambda: FakeGroq())

    response = client.post(
        "/api/chat",
        json={"message": "What did I build?"}
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"token": "I built the portal."' in response.text
    assert "[DONE]" in response.text


def test_build_messages_includes_knowledge_base_and_current_question():
    messages = main.build_messages("Explain the IP Check Portal", [])

    assert messages[0]["role"] == "system"
    assert "CANDIDATE KNOWLEDGE BASE" in messages[0]["content"]
    assert "IP Check Portal" in messages[0]["content"]
    assert messages[-1] == {
        "role": "user",
        "content": "Explain the IP Check Portal"
    }


# Corrected: backend retains the latest 8 valid history messages.
def test_build_messages_keeps_only_latest_8_valid_history_items():
    history = [
        {"role": "user", "content": f"question-{i}"}
        for i in range(15)
    ]
    history.insert(
        0,
        {"role": "system", "content": "ignore this role"}
    )

    messages = main.build_messages("current", history)
    history_messages = messages[1:-1]

    assert len(history_messages) == 8
    assert history_messages[0]["content"] == "question-7"
    assert history_messages[-1]["content"] == "question-14"
    assert all(
        m["role"] in {"user", "assistant"}
        for m in history_messages
    )


# Corrected: backend caps each history message at 4,000 characters.
def test_build_messages_caps_history_content_length():
    messages = main.build_messages(
        "current",
        [{"role": "assistant", "content": "a" * 6000}]
    )

    assert len(messages[1]["content"]) == 4000


def test_txt_job_description_extraction():
    upload = main.UploadFile(
        filename="role.txt",
        file=io.BytesIO(
            b"Python developer role requiring APIs and SQL."
        )
    )

    extracted = __import__("asyncio").run(
        main.extract_document(upload)
    )

    assert "Python developer" in extracted


def test_unsupported_job_description_file_returns_415():
    upload = main.UploadFile(
        filename="role.exe",
        file=io.BytesIO(b"not a document")
    )

    with pytest.raises(main.HTTPException) as error:
        __import__("asyncio").run(main.extract_document(upload))

    assert error.value.status_code == 415


def test_empty_txt_job_description_returns_400():
    upload = main.UploadFile(
        filename="empty.txt",
        file=io.BytesIO(b"  \n")
    )

    with pytest.raises(main.HTTPException) as error:
        __import__("asyncio").run(main.extract_document(upload))

    assert error.value.status_code == 400


def test_oversized_job_description_returns_413():
    upload = main.UploadFile(
        filename="large.txt",
        file=io.BytesIO(b"x" * (5 * 1024 * 1024 + 1))
    )

    with pytest.raises(main.HTTPException) as error:
        __import__("asyncio").run(main.extract_document(upload))

    assert error.value.status_code == 413


def test_profile_and_project_json_files_are_valid():
    app_dir = Path(main.__file__).resolve().parent

    profile = json.loads(
        (app_dir / "candidate_profile.json").read_text(
            encoding="utf-8"
        )
    )

    project_files = sorted(
        (app_dir / "projects").glob("*.json")
    )

    assert profile.get("name")
    assert len(project_files) == 5

    for path in project_files:
        project = json.loads(
            path.read_text(encoding="utf-8")
        )
        assert project.get("project_name"), (
            f"Missing project_name in {path.name}"
        )
        assert project.get("overview"), (
            f"Missing overview in {path.name}"
        )


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeResultChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeResult:
    def __init__(self, content):
        self.choices = [FakeResultChoice(content)]


class FakeMatchCompletions:
    def __init__(self, content):
        self.content = content

    def create(self, **kwargs):
        assert kwargs.get("stream", False) is False
        assert (
            "CANDIDATE KNOWLEDGE BASE"
            in kwargs["messages"][0]["content"]
        )
        return FakeResult(self.content)


class FakeMatchGroq:
    def __init__(self, content):
        self.chat = type(
            "Chat",
            (),
            {"completions": FakeMatchCompletions(content)}
        )()


def test_job_match_returns_validated_json_from_mocked_provider(
    monkeypatch
):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    payload = {
        "match_percentage": 85,
        "overall_assessment": "Relevant junior-level alignment.",
        "strong_matches": ["Python and Flask evidence"],
        "partial_matches": [],
        "gaps": ["Years of experience not specified"],
        "questions_to_verify": [
            "Confirm production deployment scope"
        ],
        "recommendation": "Proceed to a technical screen."
    }

    monkeypatch.setattr(
        main,
        "groq_client",
        lambda: FakeMatchGroq(json.dumps(payload))
    )

    response = client.post(
        "/api/match",
        files={
            "file": (
                "role.txt",
                "Python, Flask, REST APIs, SQL, and testing experience required.",
                "text/plain"
            )
        }
    )

    assert response.status_code == 200
    body = response.json()
    assert body["match_percentage"] == 85
    assert body["gaps"] == [
        "Years of experience not specified"
    ]


def test_job_match_clamps_out_of_range_score(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    payload = {
        "match_percentage": 140,
        "overall_assessment": "Assessment",
        "strong_matches": [],
        "partial_matches": [],
        "gaps": [],
        "questions_to_verify": [],
        "recommendation": "Review"
    }

    monkeypatch.setattr(
        main,
        "groq_client",
        lambda: FakeMatchGroq(json.dumps(payload))
    )

    response = client.post(
        "/api/match",
        files={
            "file": (
                "role.txt",
                "Python, Flask, REST APIs, SQL, and testing experience required.",
                "text/plain"
            )
        }
    )

    assert response.status_code == 200
    assert response.json()["match_percentage"] == 100


def test_job_match_returns_502_for_invalid_model_json(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(
        main,
        "groq_client",
        lambda: FakeMatchGroq("This is not JSON")
    )

    response = client.post(
        "/api/match",
        files={
            "file": (
                "role.txt",
                "Python, Flask, REST APIs, SQL, and testing experience required.",
                "text/plain"
            )
        }
    )

    assert response.status_code == 502
