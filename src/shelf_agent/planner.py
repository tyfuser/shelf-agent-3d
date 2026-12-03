"""Natural-language task planner supporting Real LLM Mode and Offline Scene-Graph Mode."""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterator

from .scene import Book, LibraryScene, SHELF_TIER_META, SceneValidationError

ALLOWED_TOOLS: frozenset[str] = frozenset(
    {"navigate_to", "pick_book", "place_on_shelf", "verify_shelf", "reset_scene"}
)
MAX_PLAN_STEPS: int = 32
MAX_LLM_RESPONSE_BYTES: int = 1_048_576

CATEGORY_DEFAULT_TIER: dict[str, int] = {
    "AI": 1,
    "Robotics": 2,
    "Systems": 3,
    "Math": 3,
}

COLOR_KEYWORDS: dict[str, str] = {
    "blue": "blue",
    "cyan": "cyan",
    "teal": "cyan",
    "red": "red",
    "orange": "orange",
    "green": "green",
    "emerald": "green",
    "purple": "purple",
    "violet": "purple",
}


def planner_mode() -> str:
    """Return 'openai_llm' if API credentials or custom base URL are configured, else 'local_planner'."""
    if os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_BASE_URL"):
        return "openai_llm"
    return "local_planner"


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported or invalid URL scheme in '{url}'. Only http/https allowed.")
    return url


def _parse_target_tier(text: str) -> int | None:
    lower = text.lower()
    if re.search(r"\b(top\s*shelf|shelf\s*3|tier\s*3|third\s*shelf)\b", lower):
        return 3
    if re.search(r"\b(middle\s*shelf|mid\s*shelf|shelf\s*2|tier\s*2|second\s*shelf)\b", lower):
        return 2
    if re.search(r"\b(bottom\s*shelf|lower\s*shelf|shelf\s*1|tier\s*1|first\s*shelf)\b", lower):
        return 1
    return None


def _parse_requested_categories(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    if re.search(r"\b(ai|artificial intelligence|deep learning|reinforcement)\b", lower):
        found.append("AI")
    if re.search(r"\b(robotics|robot)\b", lower):
        found.append("Robotics")
    if re.search(r"\b(systems|operating systems|os)\b", lower):
        found.append("Systems")
    if re.search(r"\b(math|linear algebra|algebra)\b", lower):
        found.append("Math")
    return found


def _parse_requested_colors(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    for kw, canonical in COLOR_KEYWORDS.items():
        if re.search(rf"\b{re.escape(kw)}\b", lower) and canonical not in found:
            found.append(canonical)
    return found


def _select_books(scene: LibraryScene, instruction: str) -> list[Book]:
    lower = instruction.lower()
    all_books = [scene.books[k] for k in sorted(scene.books)]

    # Direct title match takes top priority
    title_matches = [b for b in all_books if b.title.lower() in lower]
    if title_matches:
        return title_matches

    colors = _parse_requested_colors(lower)
    categories = _parse_requested_categories(lower)

    if colors and categories:
        both = [b for b in all_books if b.color in colors and b.category in categories]
        if both:
            return both
    if colors:
        matched = [b for b in all_books if b.color in colors]
        if matched:
            return matched
    if categories:
        matched = [b for b in all_books if b.category in categories]
        if matched:
            return matched

    # Default: all books currently on the sorting table (or all books if none on table)
    on_table = [b for b in all_books if b.location == "table"]
    return on_table if on_table else all_books


def _plan_offline(scene: LibraryScene, instruction: str) -> list[dict[str, Any]]:
    lower = instruction.strip().lower()

    if re.search(r"\b(reset|messy table|clear shelf|start over)\b", lower):
        return [
            {
                "tool": "reset_scene",
                "args": {},
                "summary": "Reset all 6 books back to the sorting table",
            }
        ]

    explicit_tier = _parse_target_tier(lower)
    by_category = bool(re.search(r"\b(by category|categor|organize all|sort all)\b", lower))
    open_any = bool(re.search(r"\b(any open|clear the table|open slots)\b", lower))

    candidates = _select_books(scene, instruction)

    # Track virtual slot occupancy while planning so multiple books never collide
    virtual_occupied: set[tuple[int, int]] = {
        (tier, slot)
        for (tier, slot), occupant in scene.shelf_slots.items()
        if occupant is not None
    }

    # If a candidate is already on a shelf and we are relocating it, free its current slot virtually
    steps: list[dict[str, Any]] = []
    for book in candidates:
        if explicit_tier is not None:
            target_tier = explicit_tier
        elif by_category or not open_any:
            target_tier = CATEGORY_DEFAULT_TIER.get(book.category, 3)
        else:
            target_tier = 1

        # Skip if already on desired shelf tier
        if book.location == "shelf" and book.shelf_tier == target_tier:
            continue

        # Free current shelf slot if moving between shelves
        if book.location == "shelf" and book.shelf_tier is not None and book.shelf_slot is not None:
            virtual_occupied.discard((book.shelf_tier, book.shelf_slot))

        # Find an open slot on target_tier (or spill to other tiers if open_any)
        chosen: tuple[int, int] | None = None
        tier_order = [target_tier] + [t for t in (1, 2, 3) if t != target_tier]
        for t in (tier_order if (open_any or explicit_tier is None) else [target_tier]):
            for s in range(4):
                if (t, s) not in virtual_occupied:
                    chosen = (t, s)
                    break
            if chosen is not None:
                break

        if chosen is None:
            continue

        t_tier, t_slot = chosen
        virtual_occupied.add((t_tier, t_slot))

        src_nav = "table" if book.location == "table" else f"shelf_{book.shelf_tier}"
        steps.append(
            {
                "tool": "navigate_to",
                "args": {"target": src_nav, "x": book.position["x"]},
                "summary": f"Navigate to {src_nav} near '{book.title}'",
            }
        )
        steps.append(
            {
                "tool": "pick_book",
                "args": {"book_id": book.id},
                "summary": f"Grasp '{book.title}' ({book.color}, {book.category})",
            }
        )
        steps.append(
            {
                "tool": "navigate_to",
                "args": {"target": f"shelf_{t_tier}", "x": scene.shelf_slot_position(t_tier, t_slot)["x"]},
                "summary": f"Carry '{book.title}' to {SHELF_TIER_META[t_tier]['label']}",
            }
        )
        steps.append(
            {
                "tool": "place_on_shelf",
                "args": {"tier": t_tier, "slot": t_slot},
                "summary": f"Place '{book.title}' on Shelf {t_tier}, Slot {t_slot + 1}",
            }
        )

    steps.append(
        {
            "tool": "verify_shelf",
            "args": {},
            "summary": "Verify final bookshelf occupancy and return arm to idle",
        }
    )
    return steps


def _validate_plan_steps(steps: Any) -> list[dict[str, Any]]:
    """Validate LLM-returned plan steps against allowlisted tools and schema limits."""
    if not isinstance(steps, list) or not steps:
        raise ValueError("LLM returned empty or invalid steps list.")
    if len(steps) > MAX_PLAN_STEPS:
        raise ValueError(f"LLM returned {len(steps)} steps, exceeding limit of {MAX_PLAN_STEPS}.")

    validated: list[dict[str, Any]] = []
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"Step {idx} must be a JSON object.")
        tool = step.get("tool")
        if not isinstance(tool, str) or tool not in ALLOWED_TOOLS:
            raise ValueError(f"Step {idx} specifies invalid or disallowed tool: {tool!r}.")
        args = step.get("args", {})
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError(f"Step {idx} 'args' must be a JSON object.")
        summary = step.get("summary")
        if summary is not None and not isinstance(summary, str):
            raise ValueError(f"Step {idx} 'summary' must be a string.")
        validated.append(
            {
                "tool": tool,
                "args": args,
                "summary": summary or f"Execute {tool}",
            }
        )
    return validated


def _plan_with_openai(
    scene_or_snapshot: LibraryScene | dict[str, Any], instruction: str
) -> list[dict[str, Any]]:
    scene_snapshot = (
        scene_or_snapshot.to_dict()
        if isinstance(scene_or_snapshot, LibraryScene)
        else scene_or_snapshot
    )
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    endpoint = _validate_http_url(f"{base_url}/chat/completions")
    api_key = os.environ.get("OPENAI_API_KEY", "local-no-key")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    system_prompt = (
        "You are an embodied 3D library robot planner. Given the current JSON scene and a user instruction, "
        "return ONLY a JSON object with a 'steps' array. Each step has 'tool', 'args', and 'summary'. "
        "Allowed tools: navigate_to(target, x?), pick_book(book_id), place_on_shelf(tier, slot), verify_shelf(), reset_scene(). "
        "Tiers are 1 (AI, bottom), 2 (Robotics, middle), 3 (Systems/Math, top). Slots are 0..3."
    )
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {"instruction": instruction, "scene": scene_snapshot},
                    separators=(",", ":"),
                ),
            },
        ],
    }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310 - scheme validated above
        raw_bytes = resp.read(MAX_LLM_RESPONSE_BYTES + 1)
        if len(raw_bytes) > MAX_LLM_RESPONSE_BYTES:
            raise ValueError("LLM response exceeded maximum allowed size.")
        raw = json.loads(raw_bytes.decode("utf-8"))

    content = raw["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response content must be a JSON object.")
    return _validate_plan_steps(parsed.get("steps"))


def generate_plan(
    scene: LibraryScene,
    instruction: str,
    *,
    scene_snapshot: dict[str, Any] | None = None,
    scene_lock: threading.Lock | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Generate a structured list of robot tool calls for the instruction."""
    lock_ctx = scene_lock if scene_lock is not None else contextlib.nullcontext()
    mode = planner_mode()
    if mode == "openai_llm":
        if scene_snapshot is None:
            with lock_ctx:
                scene_snapshot = scene.to_dict()
        try:
            # External network call executes WITHOUT holding scene_lock
            return "openai_llm", _plan_with_openai(scene_snapshot, instruction)
        except (
            urllib.error.URLError,
            TimeoutError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            json.JSONDecodeError,
        ):
            # Safe fallback to deterministic offline scene-graph planner if external endpoint is unreachable/malformed
            with lock_ctx:
                return "local_planner_fallback", _plan_offline(scene, instruction)
    with lock_ctx:
        return "local_planner", _plan_offline(scene, instruction)


def execute_instruction_stream(
    scene: LibraryScene,
    instruction: str,
    *,
    scene_lock: threading.Lock | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Plan and execute an instruction against `scene`, yielding (event_type, payload) tuples."""
    lock_ctx = scene_lock if scene_lock is not None else contextlib.nullcontext()
    t0 = time.perf_counter()

    # 1. Perceive scene under lock, then release before yielding or planning
    with lock_ctx:
        if scene.robot.estop:
            estop_snap = scene.to_dict()
            estop_latched = True
        else:
            estop_latched = False
            on_table = sum(1 for b in scene.books.values() if b.location == "table")
            on_shelf = sum(1 for b in scene.books.values() if b.location == "shelf")
            total_books = len(scene.books)
            initial_snapshot = scene.to_dict()

    if estop_latched:
        yield (
            "error",
            {
                "code": "ESTOP_LATCHED",
                "error": "Emergency Stop is latched. Release E-Stop to execute commands.",
                "scene": estop_snap,
            },
        )
        return

    yield (
        "perceive",
        {
            "summary": f"Perceived {total_books} books ({on_table} on table, {on_shelf} on shelves).",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "scene": initial_snapshot,
        },
    )

    # 2. Plan WITHOUT holding scene_lock during any external LLM network I/O
    t_plan = time.perf_counter()
    used_mode, steps = generate_plan(
        scene,
        instruction,
        scene_snapshot=initial_snapshot,
        scene_lock=scene_lock,
    )
    yield (
        "plan",
        {
            "mode": used_mode,
            "instruction": instruction,
            "step_count": len(steps),
            "steps": steps,
            "latency_ms": round((time.perf_counter() - t_plan) * 1000, 1),
        },
    )

    # 3. Execute tool calls sequentially, re-acquiring scene_lock per step and checking E-Stop
    for idx, step in enumerate(steps):
        t_step = time.perf_counter()
        tool = step.get("tool", "")
        args = step.get("args") or {}
        summary = step.get("summary") or f"Execute {tool}"

        error_payload: dict[str, Any] | None = None
        result: dict[str, Any] = {}
        step_snapshot: dict[str, Any] = {}

        with lock_ctx:
            if scene.robot.estop:
                error_payload = {
                    "step_index": idx,
                    "tool": tool,
                    "code": "ESTOP_LATCHED",
                    "error": "Emergency Stop is latched. Execution halted.",
                    "scene": scene.to_dict(),
                }
            else:
                try:
                    if tool == "navigate_to":
                        result = scene.navigate_to(
                            target=str(args.get("target", "home")),
                            x=args.get("x"),
                        )
                    elif tool == "pick_book":
                        result = scene.pick_book(str(args["book_id"]))
                    elif tool == "place_on_shelf":
                        result = scene.place_on_shelf(int(args["tier"]), int(args["slot"]))
                    elif tool == "verify_shelf":
                        result = scene.verify_shelf()
                    elif tool == "reset_scene":
                        result = {"reset": True}
                        scene.reset()
                    else:
                        raise SceneValidationError(f"Unknown tool '{tool}'.", code="UNKNOWN_TOOL")
                    step_snapshot = scene.to_dict()
                except (SceneValidationError, KeyError, TypeError, ValueError) as exc:
                    code = getattr(exc, "code", "EXECUTION_ERROR")
                    error_payload = {
                        "step_index": idx,
                        "tool": tool,
                        "code": code,
                        "error": str(exc),
                        "scene": scene.to_dict(),
                    }

        if error_payload is not None:
            yield ("error", error_payload)
            return

        yield (
            "tool_call",
            {
                "step_index": idx,
                "tool": tool,
                "args": args,
                "summary": summary,
                "result": result,
                "latency_ms": round((time.perf_counter() - t_step) * 1000, 1),
                "scene": step_snapshot,
            },
        )

    with lock_ctx:
        final_snapshot = scene.to_dict()

    yield (
        "done",
        {
            "mode": used_mode,
            "total_steps": len(steps),
            "total_latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "scene": final_snapshot,
        },
    )
