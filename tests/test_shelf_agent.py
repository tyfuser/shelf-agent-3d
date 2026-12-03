"""Comprehensive test suite for shelf-agent-3d scene, planner, and HTTP/SSE server."""

from __future__ import annotations

import http.client
import json
import math
import threading
import urllib.error
import urllib.request
from typing import Any
from unittest.mock import patch

import pytest

import shelf_agent.planner as planner_mod
from shelf_agent.planner import (
    _validate_http_url,
    _validate_plan_steps,
    execute_instruction_stream,
    generate_plan,
)
from shelf_agent.scene import LibraryScene, SceneValidationError
from shelf_agent.server import create_server


# ---------------------------------------------------------------------------
# Scene & Physical Validation Tests
# ---------------------------------------------------------------------------


def test_initial_scene_invariants() -> None:
    scene = LibraryScene()
    snap = scene.to_dict()
    assert len(snap["books"]) == 6
    assert all(b["location"] == "table" for b in snap["books"])
    assert len(snap["shelves"]) == 3
    assert all(len(t["slots"]) == 4 for t in snap["shelves"])
    assert snap["robot"]["gripper"] == "open"
    assert snap["robot"]["held_book_id"] is None
    assert snap["robot"]["estop"] is False


def test_pick_and_place_physical_validation() -> None:
    scene = LibraryScene()

    # Cannot place before picking
    with pytest.raises(SceneValidationError) as exc_empty:
        scene.place_on_shelf(1, 0)
    assert exc_empty.value.code == "GRIPPER_EMPTY"

    # Pick first book
    scene.pick_book("book_1")
    assert scene.robot.held_book_id == "book_1"
    assert scene.robot.gripper == "closed"

    # Cannot pick a second book while already holding one
    with pytest.raises(SceneValidationError) as exc_occ:
        scene.pick_book("book_2")
    assert exc_occ.value.code == "GRIPPER_OCCUPIED"

    # Place on Shelf 1, Slot 0
    scene.place_on_shelf(1, 0)
    assert scene.robot.held_book_id is None
    assert scene.books["book_1"].location == "shelf"
    assert scene.shelf_slots[(1, 0)] == "book_1"

    # Pick book_2 and attempt to place on occupied slot (1, 0)
    scene.pick_book("book_2")
    with pytest.raises(SceneValidationError) as exc_slot:
        scene.place_on_shelf(1, 0)
    assert exc_slot.value.code == "SLOT_OCCUPIED"


def test_estop_latches_and_blocks_all_actions() -> None:
    scene = LibraryScene()
    scene.set_estop(True)
    assert scene.robot.estop is True
    assert scene.robot.state == "E_STOP_LATCHED"

    with pytest.raises(SceneValidationError) as exc_nav:
        scene.navigate_to("table")
    assert exc_nav.value.code == "ESTOP_LATCHED"

    with pytest.raises(SceneValidationError) as exc_pick:
        scene.pick_book("book_1")
    assert exc_pick.value.code == "ESTOP_LATCHED"

    events = list(execute_instruction_stream(scene, "Organize all books by category"))
    assert len(events) == 1
    assert events[0][0] == "error"
    assert events[0][1]["code"] == "ESTOP_LATCHED"

    # Releasing E-Stop restores execution
    scene.set_estop(False)
    assert scene.robot.estop is False
    assert scene.robot.state == "IDLE"


# ---------------------------------------------------------------------------
# Natural-Language Planner Tests
# ---------------------------------------------------------------------------


def test_planner_organize_all_by_category() -> None:
    scene = LibraryScene()
    events = list(execute_instruction_stream(scene, "Organize all books by category"))
    event_types = [e[0] for e in events]
    assert event_types[0] == "perceive"
    assert event_types[1] == "plan"
    assert event_types[-1] == "done"

    # All 6 books should now be on their category shelves
    assert all(b.location == "shelf" for b in scene.books.values())
    assert scene.books["book_1"].shelf_tier == 1  # AI -> Tier 1
    assert scene.books["book_2"].shelf_tier == 1  # AI -> Tier 1
    assert scene.books["book_3"].shelf_tier == 2  # Robotics -> Tier 2
    assert scene.books["book_4"].shelf_tier == 2  # Robotics -> Tier 2
    assert scene.books["book_5"].shelf_tier == 3  # Systems -> Tier 3
    assert scene.books["book_6"].shelf_tier == 3  # Math -> Tier 3


def test_planner_specific_color_and_shelf() -> None:
    scene = LibraryScene()
    events = list(execute_instruction_stream(scene, "Move the Red Robotics book to Top Shelf"))
    assert events[-1][0] == "done"
    assert scene.books["book_3"].location == "shelf"
    assert scene.books["book_3"].shelf_tier == 3
    # Other books remain on table
    assert sum(1 for b in scene.books.values() if b.location == "table") == 5


def test_planner_category_to_explicit_shelf_and_reset() -> None:
    scene = LibraryScene()
    events = list(execute_instruction_stream(scene, "Put all AI books on Shelf 2"))
    assert events[-1][0] == "done"
    assert scene.books["book_1"].shelf_tier == 2
    assert scene.books["book_2"].shelf_tier == 2

    # Reset via natural language
    mode, steps = generate_plan(scene, "reset table")
    assert mode == "local_planner"
    assert steps[0]["tool"] == "reset_scene"
    reset_events = list(execute_instruction_stream(scene, "reset table"))
    assert reset_events[-1][0] == "done"
    assert all(b.location == "table" for b in scene.books.values())


def test_url_scheme_validation() -> None:
    assert _validate_http_url("https://api.openai.com/v1/chat/completions").startswith("https://")
    assert _validate_http_url("http://127.0.0.1:8000/v1/chat/completions").startswith("http://")
    with pytest.raises(ValueError):
        _validate_http_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        _validate_http_url("ftp://example.com/v1")


# ---------------------------------------------------------------------------
# HTTP & SSE Server Integration Tests
# ---------------------------------------------------------------------------


@pytest.fixture()
def live_server_url() -> Any:
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()
    srv.server_close()


def _http_json(url: str, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_http_health_scene_estop_reset_and_index(live_server_url: str) -> None:
    # GET / serves docs/index.html
    with urllib.request.urlopen(f"{live_server_url}/", timeout=5) as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8")
        assert "shelf-agent-3d" in html

    # GET /api/health
    status, health = _http_json(f"{live_server_url}/api/health")
    assert status == 200
    assert health["status"] == "ok"
    assert health["mode"] in ("local_planner", "openai_llm")
    assert health["estop"] is False

    # GET /api/scene
    status, scene_data = _http_json(f"{live_server_url}/api/scene")
    assert status == 200
    assert len(scene_data["books"]) == 6

    # POST /api/estop (toggle on, then explicitly off)
    status, estop_on = _http_json(f"{live_server_url}/api/estop", method="POST", body={})
    assert status == 200
    assert estop_on["estop"] is True

    status, estop_off = _http_json(f"{live_server_url}/api/estop", method="POST", body={"active": False})
    assert status == 200
    assert estop_off["estop"] is False

    # POST /api/reset
    status, reset_resp = _http_json(f"{live_server_url}/api/reset", method="POST", body={})
    assert status == 200
    assert reset_resp["status"] == "reset"


def test_http_plan_sse_stream_and_invalid_payloads(live_server_url: str) -> None:
    # Empty instruction -> 400
    status, err = _http_json(f"{live_server_url}/api/plan", method="POST", body={"instruction": "   "})
    assert status == 400
    assert "error" in err

    # Missing instruction -> 400
    status, err = _http_json(f"{live_server_url}/api/plan", method="POST", body={})
    assert status == 400
    assert "error" in err

    # Valid SSE plan stream
    req = urllib.request.Request(
        f"{live_server_url}/api/plan",
        data=json.dumps({"instruction": "Move the Red Robotics book to Top Shelf"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert resp.status == 200
        assert "text/event-stream" in resp.headers.get("Content-Type", "")
        raw_sse = resp.read().decode("utf-8")

    assert "event: perceive" in raw_sse
    assert "event: plan" in raw_sse
    assert "event: tool_call" in raw_sse
    assert "event: done" in raw_sse


# ---------------------------------------------------------------------------
# Security, Validation & Concurrency Hardening Tests
# ---------------------------------------------------------------------------


def test_scene_rejects_non_finite_coordinates() -> None:
    scene = LibraryScene()
    for bad_x in (float("nan"), float("inf"), float("-inf"), math.nan, True):
        with pytest.raises(SceneValidationError) as exc:
            scene.navigate_to("table", x=bad_x)
        assert exc.value.code == "INVALID_COORDINATE"


def test_malformed_llm_step_schema_falls_back_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    scene = LibraryScene()

    bad_payloads: list[dict[str, Any]] = [
        {"steps": ["not-a-dict"]},
        {"steps": [{"tool": "rm_rf", "args": {}}]},
        {"steps": [{"tool": "navigate_to", "args": ["bad", "list"]}]},
        {"steps": [{"tool": "verify_shelf", "args": {}} for _ in range(33)]},
        {"steps": []},
    ]

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self, n: int = -1) -> bytes:
            return self._body[:n] if n >= 0 else self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

    for payload in bad_payloads:
        envelope = {"choices": [{"message": {"content": json.dumps(payload)}}]}
        encoded = json.dumps(envelope).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=_FakeResp(encoded)):
            mode, steps = generate_plan(scene, "Move the Red Robotics book to Top Shelf")
        assert mode == "local_planner_fallback"
        assert len(steps) > 0
        assert all(s["tool"] in planner_mod.ALLOWED_TOOLS for s in steps)

    # Also verify _validate_plan_steps directly rejects disallowed tools
    with pytest.raises(ValueError):
        _validate_plan_steps([{"tool": "shell_exec", "args": {}}])


def test_negative_content_length_rejected(live_server_url: str) -> None:
    parsed = urllib.parse.urlparse(live_server_url)
    conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 80, timeout=5)
    try:
        conn.putrequest("POST", "/api/plan")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", "-10")
        conn.endheaders()
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 400
        assert "Content-Length" in body["error"]
    finally:
        conn.close()


def test_concurrent_estop_does_not_deadlock_during_llm_plan(
    live_server_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    llm_entered = threading.Event()
    release_llm = threading.Event()

    def _slow_llm(scene_snapshot: Any, instruction: str) -> list[dict[str, Any]]:
        llm_entered.set()
        assert release_llm.wait(timeout=5.0), "Test timed out waiting to release slow LLM"
        return [
            {"tool": "navigate_to", "args": {"target": "table", "x": -0.15}, "summary": "Go to table"},
            {"tool": "verify_shelf", "args": {}, "summary": "Verify"},
        ]

    sse_result: dict[str, Any] = {}

    def _run_plan() -> None:
        req = urllib.request.Request(
            f"{live_server_url}/api/plan",
            data=json.dumps({"instruction": "Move the Red Robotics book to Top Shelf"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            sse_result["status"] = resp.status
            sse_result["body"] = resp.read().decode("utf-8")

    with patch.object(planner_mod, "_plan_with_openai", side_effect=_slow_llm):
        t = threading.Thread(target=_run_plan, daemon=True)
        t.start()

        # Wait until /api/plan is blocked inside _plan_with_openai
        assert llm_entered.wait(timeout=5.0)

        # /api/estop MUST succeed immediately without deadlocking on scene_lock
        status, estop_resp = _http_json(
            f"{live_server_url}/api/estop", method="POST", body={"active": True}
        )
        assert status == 200
        assert estop_resp["estop"] is True

        # Unblock the slow LLM call; execution must see E-Stop latched before step 0
        release_llm.set()
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert sse_result["status"] == 200
    assert "event: error" in sse_result["body"]
    assert "ESTOP_LATCHED" in sse_result["body"]


def test_cors_same_origin_by_default_and_configurable(
    live_server_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ALLOWED_ORIGIN", raising=False)
    with urllib.request.urlopen(f"{live_server_url}/api/health", timeout=5) as resp:
        assert resp.headers.get("Access-Control-Allow-Origin") is None

    monkeypatch.setenv("ALLOWED_ORIGIN", "https://example.com")
    with urllib.request.urlopen(f"{live_server_url}/api/health", timeout=5) as resp:
        assert resp.headers.get("Access-Control-Allow-Origin") == "https://example.com"
