# MediaPipe Landmarker

## Project overview

**MediaPipe Landmarker** is a Python application for **real-time and batch face analysis** using Google’s [MediaPipe Tasks](https://ai.google.dev/edge/mediapipe/solutions/vision) **Face Landmarker** (478 3D landmarks per face, including iris). The project packages that capability behind a small **HTTP API** and **WebSocket** streaming service, plus **local OpenCV** scripts for webcam demos—no cloud required.

Typical use cases: landmark export for games/AR, expression-aware UI, research prototypes, and teaching computer vision on the CPU.

---

## Tech stack

| Layer | Technology |
|--------|------------|
| **ML / vision** | [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision) (Tasks: Face, Pose, Hand, Holistic) |
| **API** | [FastAPI](https://fastapi.tiangolo.com/) |
| **Server** | [Uvicorn](https://www.uvicorn.org/) (ASGI) |
| **Real-time I/O** | [WebSockets](https://fastapi.tiangolo.com/advanced/websockets/) (starlette) |
| **Imaging** | [OpenCV](https://opencv.org/) (`cv2`), [NumPy](https://numpy.org/) |
| **Uploads** | `python-multipart` |

`requirements.txt` pins minimum versions: `mediapipe`, `opencv-python`, `fastapi`, `uvicorn[standard]`, `python-multipart`, `numpy`.

---

## Features

- **478 facial landmarks** per face (`x`, `y`, `z` normalized) + optional **52 ARKit-style blendshapes**
- **REST API** — `POST /detect-face` for images; JSON with grouped regions (eyes, brows, nose, lips, outline), key points, and **facial state** (blink, mouth open, head direction); optional **annotated PNG** (base64)
- **WebSocket (port 8001)** — send JPEG frames, receive JSON landmarks + **movement** tracking (per-connection)
- **Webcam: face + body** (`scripts/webcam_demo.py` — `full` mode) — face mesh, **pose** (shoulders, elbows, arms), **hands**, and **on-screen text** (face + hand activity)
- **Multi-task live** (`scripts/live_vision.py`) — **holistic** (one model: face + pose + hands) or **full** (face detector + face mesh + pose + hands)
- **Facial feature visualization** — colored contour overlays (eyes, nose, lips, etc.)
- **Auto-downloaded models** into `models/` (`.task` / `.tflite`); override with `FACE_LANDMARKER_MODEL_PATH` for the face model

**Browser:** open `/demo` on port **8000** for a simple webcam → WebSocket test page.

**Note:** “OpenPose” is a different library; this repo uses **MediaPipe Pose Landmarker** for body keypoints. Use **`http://127.0.0.1:8000`** (not `0.0.0.0`) in the browser.

---

## Screenshots / demo

The repo does not ship image files. To capture your own:

1. Run `python run.py` and open [http://127.0.0.1:8000/demo](http://127.0.0.1:8000/demo) for the browser + WebSocket demo.
2. Run `python scripts/webcam_demo.py` (default `full` mode) and screenshot the window — you should see the face mesh, green/red skeleton, hands, and status text (e.g. *Blinking*, *Hands: Left, Right*, *Hands moving*).
3. Run `python scripts/live_vision.py --mode holistic` for a full-body overlay in one pipeline.

If you add screenshots for documentation, a common layout is `docs/screenshots/` and reference them in this section, for example:

```markdown
![Webcam full mode](docs/screenshots/webcam-full.png)
```

---

## Clone from GitHub

Get a local copy of this project with [Git](https://git-scm.com/).

1. On GitHub, open the repository page and click the green **Code** button.
2. Copy the **HTTPS** or **SSH** URL (SSH requires [your SSH key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh) to be added to GitHub).

**HTTPS** (works everywhere; you may be prompted to sign in):

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

**SSH** (if you use SSH keys):

```bash
git clone git@github.com:YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

Replace `YOUR_USERNAME` and `YOUR_REPO_NAME` with your GitHub username and repository name. After `cd`, you are in the project root—continue with **How to run** below.

To update an existing clone later:

```bash
cd YOUR_REPO_NAME
git pull origin main
```

(Use `master` instead of `main` if that is your default branch.)

---

## How to run

### 1. Prerequisites

- **Python 3.10+**
- Webcam (for local scripts) / browser (for `/demo`)
- Project files (clone the repo as in **Clone from GitHub** above, or unzip a download into a folder)

### 2. Install

From the **project root** (the folder that contains `requirements.txt` and `run.py`):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On **macOS / Linux**:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On first use, model files are downloaded into `models/` (ignored by git except `.gitkeep`—see **Repository** below).

### 3. Start API + WebSocket (recommended)

```bash
python run.py
```

| Service | URL / endpoint |
|--------|-----------------|
| REST + static | [http://127.0.0.1:8000](http://127.0.0.1:8000) |
| Health | [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) |
| Browser demo | [http://127.0.0.1:8000/demo](http://127.0.0.1:8000/demo) |
| WebSocket | `ws://127.0.0.1:8001/stream` |

**Separate processes:**

```bash
uvicorn app.api.rest:app --host 0.0.0.0 --port 8000
uvicorn app.websocket.server:app --host 0.0.0.0 --port 8001
```

### 4. Webcam (no server)

```bash
# Face + pose (arms/elbows) + hands + on-screen status
python scripts/webcam_demo.py

# Face only (lighter)
python scripts/webcam_demo.py --mode face
```

Press **q** to quit. First **full** run may download `pose_landmarker_lite.task` and `hand_landmarker.task` into `models/`.

### 5. Holistic / full vision stack (optional)

```bash
python scripts/live_vision.py --mode holistic
python scripts/live_vision.py --mode full
```

---

## API quick reference

**`POST /detect-face`** — form field `file` (image). Query params include `return_annotated_image`, `include_blendshapes`, `include_features`.

**`GET /health`**, **`GET /`**, **`GET /demo`**

**WebSocket** `ws://127.0.0.1:8001/stream` — binary JPEG in; JSON with landmarks, grouped features, and movement (when enabled).

Details and `curl` / Python examples are in the sections below and match the full response shapes described earlier in this file’s history; see `app/api/rest.py` and `app/websocket/server.py` for the latest.

---

## Project layout

```
├── app/
│   ├── main.py
│   ├── api/rest.py
│   ├── websocket/server.py
│   ├── analysis/          # facial_states, hand_activity
│   ├── services/          # face + body (pose/hand) sessions
│   └── utils/             # regions, serialization, task_drawing, feature_highlight, face_mesh_connections
├── models/                # *.task / *.tflite (downloaded; gitignored)
├── scripts/
│   ├── webcam_demo.py
│   └── live_vision.py
├── static/demo.html
├── run.py
├── requirements.txt
└── README.md
```

---

## Full REST / WebSocket documentation

The following subsections keep the original detailed API tables, JSON examples, and client snippets.

### Ports

| Port | Service | Role |
|------|---------|------|
| **8000** | FastAPI (REST) | `POST /detect-face`, `GET /health`, `GET /demo` |
| **8001** | WebSocket | `WS /stream` |

### Installation notes

4. **Model path (optional):**

   ```bash
   set FACE_LANDMARKER_MODEL_PATH=C:\path\to\face_landmarker.task
   ```

### REST — `POST /detect-face`

**URL:** `http://127.0.0.1:8000/detect-face`  
**Content-Type:** `multipart/form-data`  
**Field:** `file`

| Parameter | Default | Description |
|-----------|---------|---------------|
| `return_annotated_image` | `false` | Base64 PNG + mime when `true` |
| `include_blendshapes` | `true` | Per-face blendshape scores |
| `include_features` | `true` | Grouped landmarks, `key_features`, `movement` |

```bash
curl -s -X POST "http://127.0.0.1:8000/detect-face" -F "file=@photo.jpg" | python -m json.tool
```

```python
import requests
url = "http://127.0.0.1:8000/detect-face"
with open("photo.jpg", "rb") as f:
    r = requests.post(url, files={"file": f}, params={"include_blendshapes": True})
r.raise_for_status()
print(r.json()["face_count"])
```

### WebSocket protocol

1. Connect to `ws://127.0.0.1:8001/stream`
2. Send **binary** JPEG bytes per frame
3. Receive **text** JSON (landmarks, features, `frame` size, movement tracking)
4. Text ping: `{"type":"ping"}` → `{"type":"pong"}`

```bash
pip install websockets
```

```python
import asyncio, cv2, websockets
async def main():
    cap = cv2.VideoCapture(0)
    async with websockets.connect("ws://127.0.0.1:8001/stream") as ws:
        for _ in range(30):
            ok, frame = cap.read()
            if not ok: break
            _, buf = cv2.imencode(".jpg", frame)
            await ws.send(buf.tobytes())
            print((await ws.recv())[:200])
asyncio.run(main())
```

### Live stream modes (`live_vision.py`)

| Mode | Description |
|------|-------------|
| **holistic** | Holistic Landmarker: face + pose + hands |
| **full** | Face detector + face mesh + pose + hand landmarkers |

Overlay: red points, green lines (and similar for face boxes in full mode).

---

## Repository (.gitignore)

A `.gitignore` is included so you do not commit **virtualenvs**, **`__pycache__`**, **IDE junk**, and **downloaded model binaries** (`.task`, `.tflite` under `models/`). The `models/` folder keeps a `.gitkeep` so the directory exists in git. Re-clone: run the app once to re-download models.

---

## Troubleshooting

- **Windows DLL / policy errors:** Some environments block MediaPipe’s native library; allow Python or use an unrestricted machine.
- **Camera:** Use `--camera 1` etc. in scripts if the default index is wrong.
- **First run:** Downloads and model warmup can be slow.
- **Browser address:** Use `127.0.0.1` or `localhost`, not `0.0.0.0`.

---

## License

The vendored `app/utils/face_mesh_connections.py` follows the [MediaPipe license](https://www.apache.org/licenses/LICENSE-2.0). Use MediaPipe and its models in accordance with Google’s terms.
