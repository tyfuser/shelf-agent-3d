"""Structured 3D library world model with deterministic physical validation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# Coordinate conventions (meters, right-handed Y-up matching Three.js):
# - Sorting table centered at (x=0.0, z=1.65), top surface at y=0.76
# - 3-tier bookshelf centered at (x=0.0, z=-1.55), facing +Z
# - Robot mobile base operates in the aisle between z=-0.65 and z=0.85

TABLE_SLOTS: list[dict[str, float]] = [
    {"x": -0.75, "y": 0.78, "z": 1.52},
    {"x": -0.45, "y": 0.78, "z": 1.72},
    {"x": -0.15, "y": 0.78, "z": 1.55},
    {"x": 0.15, "y": 0.78, "z": 1.74},
    {"x": 0.45, "y": 0.78, "z": 1.54},
    {"x": 0.75, "y": 0.78, "z": 1.70},
]

SHELF_TIER_META: dict[int, dict[str, Any]] = {
    1: {"tier": 1, "name": "Shelf 1", "label": "Tier 1: AI", "category": "AI", "y": 0.62},
    2: {"tier": 2, "name": "Shelf 2", "label": "Tier 2: Robotics", "category": "Robotics", "y": 1.16},
    3: {"tier": 3, "name": "Shelf 3", "label": "Tier 3: Systems", "category": "Systems", "y": 1.70},
}

SHELF_SLOT_XS: list[float] = [-0.66, -0.22, 0.22, 0.66]
SHELF_Z: float = -1.48

WAYPOINTS: dict[str, dict[str, float]] = {
    "home": {"x": 0.0, "z": 0.15, "yaw": 0.0},
    "table": {"x": 0.0, "z": 0.78, "yaw": 0.0},
    "shelf": {"x": 0.0, "z": -0.62, "yaw": 3.14159},
    "shelf_1": {"x": 0.0, "z": -0.62, "yaw": 3.14159},
    "shelf_2": {"x": 0.0, "z": -0.62, "yaw": 3.14159},
    "shelf_3": {"x": 0.0, "z": -0.62, "yaw": 3.14159},
}


class SceneValidationError(ValueError):
    """Raised when an action violates physical or safety invariants."""

    def __init__(self, message: str, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise SceneValidationError(
            f"Invalid coordinate '{name}': boolean is not allowed.",
            code="INVALID_COORDINATE",
        )
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise SceneValidationError(
            f"Invalid coordinate '{name}': {value!r} is not a number.",
            code="INVALID_COORDINATE",
        ) from exc
    if not math.isfinite(num):
        raise SceneValidationError(
            f"Invalid coordinate '{name}': {value!r} must be finite.",
            code="INVALID_COORDINATE",
        )
    return num


@dataclass
class Book:
    id: str
    title: str
    short_label: str
    category: str
    color: str
    hex_color: str
    location: str  # "table" | "gripper" | "shelf"
    table_slot: int | None = None
    shelf_tier: int | None = None
    shelf_slot: int | None = None
    position: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "short_label": self.short_label,
            "category": self.category,
            "color": self.color,
            "hex_color": self.hex_color,
            "location": self.location,
            "table_slot": self.table_slot,
            "shelf_tier": self.shelf_tier,
            "shelf_slot": self.shelf_slot,
            "position": dict(self.position),
        }


@dataclass
class RobotState:
    x: float = 0.0
    z: float = 0.15
    yaw: float = 0.0
    arm_target: dict[str, float] = field(
        default_factory=lambda: {"x": 0.0, "y": 1.05, "z": 0.55}
    )
    gripper: str = "open"  # "open" | "closed"
    held_book_id: str | None = None
    estop: bool = False
    state: str = "IDLE"  # "IDLE" | "EXECUTING" | "E_STOP_LATCHED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "base": {"x": round(self.x, 3), "z": round(self.z, 3), "yaw": round(self.yaw, 4)},
            "arm_target": {k: round(v, 3) for k, v in self.arm_target.items()},
            "gripper": self.gripper,
            "held_book_id": self.held_book_id,
            "estop": self.estop,
            "state": self.state,
        }


def _initial_books() -> list[Book]:
    specs = [
        ("book_1", "Deep Learning", "DL · AI", "AI", "blue", "#3b82f6", 0),
        ("book_2", "Reinforcement Learning", "RL · AI", "AI", "cyan", "#06b6d4", 1),
        ("book_3", "Modern Robotics", "ROB · R", "Robotics", "red", "#ef4444", 2),
        ("book_4", "Probabilistic Robotics", "PROB · R", "Robotics", "orange", "#f97316", 3),
        ("book_5", "Operating Systems", "OS · SYS", "Systems", "green", "#10b981", 4),
        ("book_6", "Linear Algebra", "LA · MATH", "Math", "purple", "#a855f7", 5),
    ]
    books: list[Book] = []
    for bid, title, short_label, cat, color, hex_color, tslot in specs:
        pos = dict(TABLE_SLOTS[tslot])
        books.append(
            Book(
                id=bid,
                title=title,
                short_label=short_label,
                category=cat,
                color=color,
                hex_color=hex_color,
                location="table",
                table_slot=tslot,
                position=pos,
            )
        )
    return books


class LibraryScene:
    """Mutable 3D library scene with strict physical and E-Stop invariants."""

    def __init__(self) -> None:
        self.books: dict[str, Book] = {}
        self.shelf_slots: dict[tuple[int, int], str | None] = {}
        self.robot: RobotState = RobotState()
        self.step_count: int = 0
        self.reset()

    def reset(self) -> dict[str, Any]:
        """Reset all books back onto the messy sorting table and clear E-Stop."""
        self.books = {b.id: b for b in _initial_books()}
        self.shelf_slots = {
            (tier, slot): None for tier in (1, 2, 3) for slot in range(4)
        }
        self.robot = RobotState()
        self.step_count = 0
        return self.to_dict()

    def _require_no_estop(self) -> None:
        if self.robot.estop:
            raise SceneValidationError(
                "Action blocked: Emergency Stop (E-Stop) is latched. Release E-Stop before commanding the robot.",
                code="ESTOP_LATCHED",
            )

    def set_estop(self, active: bool) -> dict[str, Any]:
        self.robot.estop = bool(active)
        self.robot.state = "E_STOP_LATCHED" if self.robot.estop else "IDLE"
        return self.to_dict()

    def toggle_estop(self) -> dict[str, Any]:
        return self.set_estop(not self.robot.estop)

    def shelf_slot_position(self, tier: int, slot: int) -> dict[str, float]:
        if isinstance(tier, bool) or tier not in SHELF_TIER_META:
            raise SceneValidationError(f"Invalid shelf tier: {tier}. Must be 1, 2, or 3.")
        if isinstance(slot, bool) or slot not in range(4):
            raise SceneValidationError(f"Invalid shelf slot: {slot}. Must be 0..3.")
        return {
            "x": SHELF_SLOT_XS[slot],
            "y": SHELF_TIER_META[tier]["y"],
            "z": SHELF_Z,
        }

    def first_free_slot(self, tier: int) -> int | None:
        if tier not in SHELF_TIER_META:
            return None
        for slot in range(4):
            if self.shelf_slots[(tier, slot)] is None:
                return slot
        return None

    def navigate_to(self, target: str, x: float | None = None) -> dict[str, Any]:
        self._require_no_estop()
        if target not in WAYPOINTS:
            raise SceneValidationError(
                f"Unknown navigation target '{target}'. Valid: {sorted(WAYPOINTS)}"
            )
        wp = WAYPOINTS[target]
        raw_x = wp["x"] if x is None else _validate_finite_float(x, "x")
        raw_z = _validate_finite_float(wp["z"], "z")
        raw_yaw = _validate_finite_float(wp["yaw"], "yaw")
        self.robot.x = max(-0.9, min(0.9, raw_x))
        self.robot.z = raw_z
        self.robot.yaw = raw_yaw
        self.robot.state = "EXECUTING"
        self.step_count += 1
        return {
            "target": target,
            "base": {"x": self.robot.x, "z": self.robot.z, "yaw": self.robot.yaw},
        }

    def pick_book(self, book_id: str) -> dict[str, Any]:
        self._require_no_estop()
        if self.robot.held_book_id is not None:
            raise SceneValidationError(
                f"Cannot pick '{book_id}': gripper is already holding '{self.robot.held_book_id}'.",
                code="GRIPPER_OCCUPIED",
            )
        book = self.books.get(book_id)
        if book is None:
            raise SceneValidationError(f"Unknown book_id '{book_id}'.", code="BOOK_NOT_FOUND")
        if book.location == "gripper":
            raise SceneValidationError(f"Book '{book_id}' is already in the gripper.")

        # Clear previous shelf slot if picked from a shelf
        if book.location == "shelf" and book.shelf_tier is not None and book.shelf_slot is not None:
            self.shelf_slots[(book.shelf_tier, book.shelf_slot)] = None

        self.robot.x = max(-0.85, min(0.85, book.position["x"]))
        self.robot.arm_target = dict(book.position)
        self.robot.gripper = "closed"
        self.robot.held_book_id = book.id
        self.robot.state = "EXECUTING"

        book.location = "gripper"
        book.table_slot = None
        book.shelf_tier = None
        book.shelf_slot = None
        self.step_count += 1
        return {
            "book_id": book.id,
            "title": book.title,
            "arm_target": dict(self.robot.arm_target),
        }

    def place_on_shelf(self, tier: int, slot: int) -> dict[str, Any]:
        self._require_no_estop()
        if self.robot.held_book_id is None:
            raise SceneValidationError(
                "Cannot place on shelf: gripper is not holding any book.",
                code="GRIPPER_EMPTY",
            )
        pos = self.shelf_slot_position(tier, slot)
        occupant = self.shelf_slots[(tier, slot)]
        if occupant is not None:
            raise SceneValidationError(
                f"Cannot place on Shelf {tier} slot {slot}: already occupied by '{occupant}'.",
                code="SLOT_OCCUPIED",
            )

        book = self.books[self.robot.held_book_id]
        self.robot.x = max(-0.85, min(0.85, pos["x"]))
        self.robot.z = WAYPOINTS["shelf"]["z"]
        self.robot.yaw = WAYPOINTS["shelf"]["yaw"]
        self.robot.arm_target = dict(pos)
        self.robot.gripper = "open"
        self.robot.held_book_id = None
        self.robot.state = "EXECUTING"

        book.location = "shelf"
        book.shelf_tier = tier
        book.shelf_slot = slot
        book.table_slot = None
        book.position = dict(pos)
        self.shelf_slots[(tier, slot)] = book.id
        self.step_count += 1
        return {
            "book_id": book.id,
            "title": book.title,
            "tier": tier,
            "slot": slot,
            "position": dict(pos),
        }

    def verify_shelf(self) -> dict[str, Any]:
        on_shelf = [b for b in self.books.values() if b.location == "shelf"]
        on_table = [b for b in self.books.values() if b.location == "table"]
        if not self.robot.estop:
            self.robot.state = "IDLE"
        return {
            "books_on_shelf": len(on_shelf),
            "books_on_table": len(on_table),
            "held_book_id": self.robot.held_book_id,
            "estop": self.robot.estop,
        }

    def to_dict(self) -> dict[str, Any]:
        tiers = []
        for tier_id in (1, 2, 3):
            meta = SHELF_TIER_META[tier_id]
            slots = []
            for slot_idx in range(4):
                slots.append(
                    {
                        "slot": slot_idx,
                        "book_id": self.shelf_slots[(tier_id, slot_idx)],
                        "position": self.shelf_slot_position(tier_id, slot_idx),
                    }
                )
            tiers.append({**meta, "slots": slots})

        return {
            "books": [self.books[k].to_dict() for k in sorted(self.books)],
            "shelves": tiers,
            "robot": self.robot.to_dict(),
            "step_count": self.step_count,
        }
