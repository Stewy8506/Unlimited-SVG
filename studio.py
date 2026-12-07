"""Local Unlimited-SVG Studio — FastAPI + SSE inference server for static/index.html."""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import uuid
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from engine import (
    DEFAULT_MAX_TOTAL_TOKENS,
    DEFAULT_TAKE_TOKENS,
    LMStudioCompletionsEngine,
    MLXUnlimitedSVGEngine,
)
from model_discovery import (
    DEFAULT_LMSTUDIO_MODELS_DIR,
    discover_lmstudio_models,
)
from preprocess import (
    composite_region_svg,
    prepare_image_bytes_to_path,
    prepare_image_to_path,
    prepare_region_crop_to_path,
)

BASE_DIR = Path(__file__).resolve().parent
HTML_FILE = BASE_DIR / "static" / "index.html"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Unlimited-SVG Local Studio")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

mlx_engine = MLXUnlimitedSVGEngine()
active_stops: dict[str, threading.Event] = {}
active_stops_lock = threading.Lock()


class GenerateRequest(BaseModel):
    image_id: str
    backend: str = "mlx"
    model: str
    lmstudio_url: str = "http://127.0.0.1:1234"
    temperature: float = 0.0
    take_tokens: int = DEFAULT_TAKE_TOKENS
    auto_continue: bool = True
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS
    partial_svg: str = ""
    starting_take: int = 1


class RegionCrop(BaseModel):
    x: float
    y: float
    w: float
    h: float


class RegionGenerateRequest(BaseModel):
    image_id: str
    backend: str = "mlx"
    model: str
    lmstudio_url: str = "http://127.0.0.1:1234"
    temperature: float = 0.3
    take_tokens: int = DEFAULT_TAKE_TOKENS
    auto_continue: bool = True
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS
    base_svg: str
    crop: RegionCrop


class LocalImageRequest(BaseModel):
    path: str
    enhance: bool = False


@app.get("/")
def index():
    return FileResponse(HTML_FILE)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/models")
def list_models(models_dir: str | None = None):
    target_dir = models_dir or os.environ.get("LMSTUDIO_MODELS_DIR") or str(DEFAULT_LMSTUDIO_MODELS_DIR)
    models = [m.to_dict() for m in discover_lmstudio_models(target_dir)]
    return {
        "models_dir": target_dir,
        "models": models,
        "recommended_hf_repo": "Xylolabs/Unlimited-SVG-MLX-bf16",
    }


@app.get("/api/lmstudio/status")
def lmstudio_status(url: str = "http://127.0.0.1:1234"):
    return LMStudioCompletionsEngine(url).check_status()


@app.get("/api/image/{image_id}")
def get_prepared_image(image_id: str):
    img_path = UPLOAD_DIR / f"{image_id}.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(img_path, media_type="image/png")


@app.post("/api/load-local")
def load_local_image(req: LocalImageRequest):
    src = Path(req.path).expanduser().resolve()
    if not src.exists():
        raise HTTPException(status_code=404, detail=f"Image not found: {src}")
    image_id = uuid.uuid4().hex
    dst = UPLOAD_DIR / f"{image_id}.png"
    try:
        from PIL import Image, ImageOps

        with Image.open(src) as im:
            orig_w, orig_h = ImageOps.exif_transpose(im).size
        prepare_image_to_path(src, dst, enhance_low_res=req.enhance)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    return {
        "image_id": image_id,
        "filename": src.name,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "canvas": "2048x2048",
        "enhanced": req.enhance and max(orig_w, orig_h) < 1024,
    }


@app.post("/api/upload")
async def upload_image(
    file: UploadFile = File(...),
    enhance: bool = Form(False),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    image_id = uuid.uuid4().hex
    dst = UPLOAD_DIR / f"{image_id}.png"
    try:
        _, (w, h) = prepare_image_bytes_to_path(raw, dst, enhance_low_res=enhance)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    return {
        "image_id": image_id,
        "filename": file.filename or "image.png",
        "orig_width": w,
        "orig_height": h,
        "canvas": "2048x2048",
        "enhanced": enhance and max(w, h) < 1024,
    }


@app.post("/api/stop/{job_id}")
def stop_job(job_id: str):
    with active_stops_lock:
        ev = active_stops.get(job_id)
        if ev:
            ev.set()
            return {"stopped": True, "job_id": job_id}
    return {"stopped": False, "job_id": job_id}


@app.post("/api/generate")
def generate_svg(req: GenerateRequest):
    img_path = UPLOAD_DIR / f"{req.image_id}.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Uploaded image not found. Please re-upload.")
    if not req.model.strip():
        raise HTTPException(status_code=400, detail="Please select or enter a model path / repo ID.")

    job_id = uuid.uuid4().hex
    stop_event = threading.Event()
    with active_stops_lock:
        active_stops[job_id] = stop_event

    out_q: queue.Queue[dict | None] = queue.Queue()

    def _worker():
        try:
            out_q.put({"type": "job", "job_id": job_id})
            if req.backend == "mlx":
                stream = mlx_engine.stream_vectorize(
                    model_path_or_repo=req.model.strip(),
                    prepared_image_path=img_path,
                    temperature=req.temperature,
                    take_tokens=req.take_tokens,
                    auto_continue=req.auto_continue,
                    max_total_tokens=req.max_total_tokens,
                    partial_svg=req.partial_svg,
                    starting_take=req.starting_take,
                    stop_event=stop_event,
                )
            else:
                lms = LMStudioCompletionsEngine(req.lmstudio_url)
                stream = lms.stream_vectorize(
                    model_id=req.model.strip(),
                    prepared_image_path=img_path,
                    temperature=req.temperature,
                    take_tokens=req.take_tokens,
                    auto_continue=req.auto_continue,
                    max_total_tokens=req.max_total_tokens,
                    partial_svg=req.partial_svg,
                    starting_take=req.starting_take,
                    stop_event=stop_event,
                )

            for ev in stream:
                out_q.put(ev)
        except Exception as exc:
            out_q.put({"type": "error", "message": str(exc)})
        finally:
            with active_stops_lock:
                active_stops.pop(job_id, None)
            out_q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _sse():
        while True:
            item = out_q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/generate-region")
def generate_region_svg(req: RegionGenerateRequest):
    """Run a fresh 2048x2048 detail pass on a cropped region and composite into base_svg."""
    img_path = UPLOAD_DIR / f"{req.image_id}.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Uploaded image not found. Please re-upload.")
    if not req.model.strip():
        raise HTTPException(status_code=400, detail="Please select or enter a model path / repo ID.")

    job_id = uuid.uuid4().hex
    crop_path = UPLOAD_DIR / f"{req.image_id}_region_{job_id[:8]}.png"
    transform = prepare_region_crop_to_path(
        img_path,
        req.crop.x,
        req.crop.y,
        req.crop.w,
        req.crop.h,
        crop_path,
        enhance_low_res=True,
    )

    stop_event = threading.Event()
    with active_stops_lock:
        active_stops[job_id] = stop_event

    out_q: queue.Queue[dict | None] = queue.Queue()

    def _worker():
        try:
            out_q.put({"type": "job", "job_id": job_id})
            out_q.put({"type": "status", "message": "Running 2048² Region Detail pass…"})

            if req.backend == "mlx":
                stream = mlx_engine.stream_vectorize(
                    model_path_or_repo=req.model.strip(),
                    prepared_image_path=crop_path,
                    temperature=req.temperature,
                    take_tokens=req.take_tokens,
                    auto_continue=req.auto_continue,
                    max_total_tokens=req.max_total_tokens,
                    partial_svg="",
                    starting_take=1,
                    stop_event=stop_event,
                )
            else:
                lms = LMStudioCompletionsEngine(req.lmstudio_url)
                stream = lms.stream_vectorize(
                    model_id=req.model.strip(),
                    prepared_image_path=crop_path,
                    temperature=req.temperature,
                    take_tokens=req.take_tokens,
                    auto_continue=req.auto_continue,
                    max_total_tokens=req.max_total_tokens,
                    partial_svg="",
                    starting_take=1,
                    stop_event=stop_event,
                )

            for ev in stream:
                if ev.get("type") == "done":
                    merged = composite_region_svg(req.base_svg, ev.get("svg") or ev.get("raw") or "", transform)
                    ev["svg"] = merged
                    ev["raw"] = merged
                    ev["region"] = True
                out_q.put(ev)
        except Exception as exc:
            out_q.put({"type": "error", "message": str(exc)})
        finally:
            with active_stops_lock:
                active_stops.pop(job_id, None)
            try:
                crop_path.unlink(missing_ok=True)
            except OSError:
                pass
            out_q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _sse():
        while True:
            item = out_q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _already_running(base_url: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=0.6) as resp:
            return resp.status == 200
    except Exception:
        return False


def _register_image_on_running_server(base_url: str, image_path: Path) -> dict:
    import urllib.request

    payload = json.dumps({"path": str(image_path)}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/load-local",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Start Unlimited-SVG inference and open studio.html.")
    ap.add_argument("image", nargs="?", default=None, help="Optional image to auto-load and vectorize.")
    ap.add_argument("--temp", type=float, default=None, help="Optional initial temperature (0, 0.3, 0.5, 0.8).")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser.")
    args = ap.parse_args()

    host = os.environ.get("HOST", "127.0.0.1")
    base_url = f"http://{host}:{args.port}"

    if _already_running(base_url):
        target_url = base_url
        if args.image:
            src = Path(args.image).expanduser().resolve()
            info = _register_image_on_running_server(base_url, src)
            params = [f"autostart={info['image_id']}", f"filename={info['filename']}"]
            if args.temp is not None:
                params.append(f"temp={args.temp}")
            target_url = f"{base_url}/?{'&'.join(params)}"
        print(f"Unlimited-SVG Studio already running -> opening {target_url}")
        if not args.no_browser:
            webbrowser.open(target_url)
        return

    target_url = base_url
    if args.image:
        src = Path(args.image).expanduser().resolve()
        if not src.exists():
            print(f"Error: image not found: {src}", file=sys.stderr)
            raise SystemExit(1)
        image_id = uuid.uuid4().hex
        prepare_image_to_path(src, UPLOAD_DIR / f"{image_id}.png")
        params = [f"autostart={image_id}", f"filename={src.name}"]
        if args.temp is not None:
            params.append(f"temp={args.temp}")
        target_url = f"{base_url}/?{'&'.join(params)}"

    print(f"\nUnlimited-SVG Local Studio running at {target_url}\n")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(target_url)).start()
    uvicorn.run(app, host=host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
