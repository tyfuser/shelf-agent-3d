# shelf-agent-3d

**Natural-Language 3D Embodied Robot Librarian Sandbox** — command a wheeled humanoid robot in plain English to perceive, plan, grasp, and organize books in real time.

> **[Launch Live 3D Demo](https://tyfuser.github.io/shelf-agent-3d/)** — zero install, runs directly in your browser.

![shelf-agent-3d Live 3D Demo](docs/hero_demo.png)

---

## What It Does

Type any mission like *"Organize all books by category"* or *"Move the Red Robotics book to Top Shelf"* and watch the full embodied agent loop unfold live:

1. **Perceive** the 3D scene graph (6 color-coded books on a sorting table + 3-tier labeled bookshelf).
2. **Plan** a validated sequence of robot tool calls (`navigate_to`, `pick_book`, `place_on_shelf`, `verify_shelf`).
3. **Act** in 3D with smooth base navigation, 2-link analytical inverse kinematics (IK), and parallel-jaw grasping.
4. **Stress-Test Safety & Control** with a latching **Emergency Stop** (immediate damped halt) and live **Latency / Queue Policy (`DropOldest` vs `FIFO`)** sliders.

---

## Quick Start (Local Full-Stack)

Zero external Python dependencies required — uses only the Python standard library.

### Option 1: Python (1 command)
```bash
git clone https://github.com/tyfuser/shelf-agent-3d.git
cd shelf-agent-3d
PYTHONPATH=src python3 -m shelf_agent.server
```
Open **http://127.0.0.1:8090** — the frontend automatically switches from `LIVE BROWSER SANDBOX` to `CONNECTED TO BACKEND`.

### Option 2: Docker Compose
```bash
docker compose up --build
```

### Optional: Real LLM Planner Mode
By default, `shelf-agent-3d` runs a deterministic offline scene-graph planner. To connect any OpenAI-compatible model (OpenAI, Ollama, or a local `paged-infer` server):
```bash
export OPENAI_API_KEY="sk-..."
# Optional custom endpoint:
# export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
# export OPENAI_MODEL="gpt-4o-mini"
PYTHONPATH=src python3 -m shelf_agent.server
```

---

## Architecture

```text
shelf-agent-3d/
├── src/shelf_agent/
│   ├── scene.py      # 3D world model + deterministic physical & E-Stop invariants
│   ├── planner.py    # Natural-language planner (OpenAI-compatible LLM + offline scene-graph)
│   └── server.py     # Zero-dep ThreadingHTTPServer + Server-Sent Events (SSE) API
├── docs/
│   └── index.html    # Standalone Three.js 3D app (+ 2D isometric Canvas fallback)
├── tests/
│   └── test_shelf_agent.py
├── Dockerfile
└── docker-compose.yml
```

### HTTP + SSE API

| Endpoint | Method | Description |
| --- | --- | --- |
| `/` | `GET` | Interactive 3D web application |
| `/api/health` | `GET` | Server status, active planner mode, and E-Stop state |
| `/api/scene` | `GET` | Full 3D scene JSON snapshot |
| `/api/plan` | `POST` | Validates `{"instruction": "..."}` and streams SSE (`perceive`, `plan`, `tool_call`, `done`, `error`) |
| `/api/reset` | `POST` | Resets all books back to the sorting table |
| `/api/estop` | `POST` | Toggles or sets latching Emergency Stop (`{"active": true\|false}`) |

---

## Running Tests

```bash
PYTHONPATH=src pytest -v
```

## License

MIT
