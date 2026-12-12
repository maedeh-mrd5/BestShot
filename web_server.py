"""
web_server.py - bridge between the bin web UI and the photo-culling code.

Works on a laptop and on Kaggle (behind a tunnel).

Run on a laptop (inside the photo-culling folder):
    PYTHONPATH=src:. python web_server.py          ->  http://127.0.0.1:8000

Run on Kaggle: the notebook kaggle_run.ipynb imports this file, warms the models up,
starts serve() in a thread and creates the tunnel.

Grouping (configs/default.yaml -> modes.default): BEiT-Large features + Agglomerative clustering
(Average linkage) + Absorb.
Absorb: clusters of <= 2 images are merged into the nearest large cluster when it is closer than 0.74.
The slider value (default 0.4) is the distance threshold of the Agglomerative clustering.
Time windows: if the photos carry a capture time (EXIF), photos taken close in time (gap <= 60 s) form a
window and clustering runs inside every window; if they do not, clustering runs over all photos together.
Quality scoring (quality_adapter.py: sharpness, exposure, faces, eyes, expression) is shared.
Final-photo weights: all five criteria count the same by default (20 % each); the user can change how much each one
counts on the results page. The page recomputes the total scores and the recommended photo of every group itself
(instantly, no new analysis) from the per-criterion scores and the "scoring" block of the result.
Faces: RetinaFace (MobileNetV2); smile: CLIP ViT-B/32 zero-shot; open/closed eyes: ViT-base closed_eyes classifier.

Optional environment variables:
    PORT             port (default 8000)
    THREADS          number of CPU threads for PyTorch (default 4; use 2 on a hot laptop)
    BATCH_SIZE       feature-extraction batch size (default: features.batch_size from the config, 8)
    BESTSHOT_TOKEN   if set, every /api request must carry a matching X-Token header
    FACE_CHUNK       photos per batch in the face analysis (default 16)
    FACE_WORKERS     helper threads that decode photos while the models work (default: CPU cores - 1, at most 4)

API flow (small requests, so it stays stable behind a tunnel):
    1) POST /api/session                  -> {id}
    2) POST /api/session/<id>/upload      -> several small batches of images
    3) POST /api/session/<id>/analyze     -> the analysis starts in the background
    4) GET  /api/session/<id>/status      -> progress; the result at the end
"""
from __future__ import annotations

import hmac
import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

try:
    import torch
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))  # only affects the CPU
except ImportError:  # pragma: no cover
    torch = None

from photoculling.io.loader import build_records
from photoculling.features import build_extractor
from photoculling.features.base import extract_with_cache
from photoculling.grouping.pipeline import group_images
from photoculling.grouping.time_window import should_use_time_windows, split_into_time_windows
from photoculling.io.exif import _parse_timestamp
from photoculling.utils import load_config

from quality_adapter import combine_group, face_status, prepare_images, score_group, scoring_info

# ---------------- settings (everything comes from configs/default.yaml) ----------------
ROOT = Path(__file__).resolve().parent
CFG = load_config(str(ROOT / "configs" / "default.yaml"))
FEATURES_CFG = CFG["features"]

GROUPING_CFG = CFG["grouping"]
TIME_GAP = float(GROUPING_CFG["time_gap_seconds"])                    # 60 s between shots = new window
MIN_TIME_FRACTION = float(GROUPING_CFG.get("min_timestamp_fraction", 0.5))
MODES = CFG["modes"]                                           # one entry: "default"
DEFAULT_MODE = "default"
DEFAULT_THRESHOLD = float(MODES[DEFAULT_MODE]["distance_threshold"])   # 0.4 (the slider default)

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PORT = int(os.environ.get("PORT", 8000))  # 5000 is often taken on macOS (AirPlay)
TOKEN = os.environ.get("BESTSHOT_TOKEN", "")
SESSION_TTL = 2 * 3600   # seconds; older sessions are deleted

WEB_DIR = ROOT / "web"
SESS_ROOT = Path(tempfile.mkdtemp(prefix="bestshot_"))

app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 ** 2   # one request (one upload batch) is at most 512 MB
app.config["MAX_FORM_PARTS"] = 5000

_extractors: dict = {}
_model_lock = threading.Lock()   # only one analysis uses the model at a time
_sessions: dict = {}
_sessions_lock = threading.Lock()
_SID_RE = re.compile(r"^[0-9a-f]{32}$")


# ---------------- helpers ----------------
def get_extractor(mode: str):
    """The feature extractor (BEiT-Large) is created once, on first use."""
    kind = MODES[mode]["extractor"]
    if kind not in _extractors:
        ex = build_extractor(FEATURES_CFG, kind)
        if os.environ.get("BATCH_SIZE"):
            ex.batch_size = int(os.environ["BATCH_SIZE"])
        _extractors[kind] = ex
    return _extractors[kind]


def warmup() -> None:
    """Load the feature model and the face models (RetinaFace, CLIP smile, ViT eye state) now, so the first
    analysis starts fast and any download/installation problem shows up before the user opens the page."""
    with _model_lock:
        for mode in MODES:
            extractor = get_extractor(mode)
            if hasattr(extractor, "_load_model"):
                extractor._load_model()
    err = face_status()
    print("Face analysis (RetinaFace + CLIP smile + ViT eyes):", "enabled" if err is None else f"disabled -> {err}")


def _model_id(mode: str) -> str:
    kind = MODES[mode]["extractor"]
    return FEATURES_CFG[kind].get("hf_model_id", kind)


def mode_info(mode: str) -> dict:
    m = MODES[mode]
    ab = m.get("absorb") or {}
    return {
        "mode": mode,
        "label": m["label"],
        "model": _model_id(mode),
        "clustering": "agglomerative",
        "linkage": m["linkage"],
        "absorb": bool(ab.get("enabled")),
        "absorb_threshold": float(ab["distance_threshold"]) if ab.get("enabled") else None,
        "absorb_max_size": int(ab.get("max_size", 2)) if ab.get("enabled") else None,
    }


def device_info() -> dict:
    if torch is not None and torch.cuda.is_available():
        return {"device": "cuda", "name": torch.cuda.get_device_name(0)}
    return {"device": "cpu", "name": "CPU"}


def method_info() -> dict:
    return {"default_threshold": DEFAULT_THRESHOLD, "default_mode": DEFAULT_MODE,
            "modes": [mode_info(m) for m in MODES]}


def _sweep():
    """Delete old sessions."""
    now = time.time()
    with _sessions_lock:
        old = [sid for sid, s in _sessions.items() if now - s["created"] > SESSION_TTL]
        for sid in old:
            shutil.rmtree(_sessions[sid]["dir"], ignore_errors=True)
            del _sessions[sid]


def _session_or_404(sid: str):
    return _sessions.get(sid) if _SID_RE.match(sid) else None


@app.after_request
def no_cache_for_pages(resp):
    """The page files are tiny; never serve an old cached copy after the code has been updated."""
    if not request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.before_request
def check_token():
    if TOKEN and request.path.startswith("/api/"):
        if not hmac.compare_digest(request.headers.get("X-Token", ""), TOKEN):
            return jsonify(error="توکن نامعتبر است؛ صفحه را با آدرس کامل (شامل ?token=…) باز کنید"), 401


# ---------------- routes ----------------
@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/api/health")
def health():
    return jsonify(ok=True, **device_info(), **method_info())


@app.post("/api/session")
def create_session():
    _sweep()
    sid = uuid.uuid4().hex
    sdir = SESS_ROOT / sid
    (sdir / "images").mkdir(parents=True)
    with _sessions_lock:
        _sessions[sid] = {"created": time.time(), "dir": sdir, "names": {}, "times": {}, "job": None}
    return jsonify(id=sid)


@app.post("/api/session/<sid>/upload")
def upload(sid):
    s = _session_or_404(sid)
    if s is None:
        return jsonify(error="نشست پیدا نشد (ممکن است منقضی شده یا سرور دوباره راه‌اندازی شده باشد)"), 404
    files = request.files.getlist("files")
    try:
        indices = json.loads(request.form.get("indices", "[]"))
        assert len(indices) == len(files) and all(isinstance(i, int) and 0 <= i < 100000 for i in indices)
    except Exception:
        return jsonify(error="درخواست آپلود نامعتبر است"), 400

    # Capture times read by the browser (the browser shrinks big JPEGs before upload, which removes the
    # EXIF block); an optional list aligned with `indices`: "YYYY:MM:DD HH:MM:SS[.sub]" or null.
    try:
        times = json.loads(request.form.get("times", "[]"))
        if not isinstance(times, list) or len(times) != len(files):
            times = [None] * len(files)
    except Exception:
        times = [None] * len(files)

    # The file name depends only on the image index, so re-sending a batch (a retry after a
    # network hiccup) simply overwrites the same files and is always safe.
    for idx, f, t in zip(indices, files, times):
        if isinstance(t, str) and len(t) <= 40:
            s["times"][idx] = t
        ext = Path(f.filename or "").suffix.lower()
        if ext not in ALLOWED_EXT:
            ext = ".jpg"
        f.save(s["dir"] / "images" / f"{idx:05d}{ext}")
        s["names"][idx] = f.filename or f"image_{idx}"
    return jsonify(received=len(files), total=len(s["names"]))


@app.post("/api/session/<sid>/analyze")
def analyze(sid):
    s = _session_or_404(sid)
    if s is None:
        return jsonify(error="نشست پیدا نشد (ممکن است منقضی شده یا سرور دوباره راه‌اندازی شده باشد)"), 404
    if len(s["names"]) < 2:
        return jsonify(error="حداقل دو تصویر لازم است"), 400
    if s["job"] and s["job"]["state"] == "running":
        return jsonify(error="تحلیل قبلی هنوز در حال اجراست"), 409
    try:
        threshold = float(request.form.get("threshold") or (request.get_json(silent=True) or {}).get("threshold", DEFAULT_THRESHOLD))
    except (TypeError, ValueError):
        threshold = DEFAULT_THRESHOLD
    threshold = min(max(threshold, 0.05), 1.0)
    mode = DEFAULT_MODE        # (an old cached page may still send a "mode" field; it is ignored)

    s["job"] = {"state": "running", "progress": 0.0, "label": "در صف…", "result": None, "error": None}
    threading.Thread(target=_run_job, args=(s, threshold, mode), daemon=True).start()
    return jsonify(started=True), 202


@app.get("/api/session/<sid>/status")
def status(sid):
    s = _session_or_404(sid)
    if s is None or not s["job"]:
        return jsonify(error="نشست یا تحلیل پیدا نشد (ممکن است سرور دوباره راه‌اندازی شده باشد)"), 404
    j = s["job"]
    out = {"state": j["state"], "progress": j["progress"], "label": j["label"]}
    if j["state"] == "done":
        out["result"] = j["result"]
    if j["state"] == "error":
        out["error"] = j["error"]
    return jsonify(out)


# ---------------- analysis (background thread) ----------------
def _fill_timestamps(s: dict, records) -> None:
    """EXIF read from the uploaded file wins; otherwise use the time the browser extracted before resizing."""
    for rec in records:
        if rec.timestamp is None:
            raw = s["times"].get(int(Path(rec.path).stem))
            if raw:
                sub = None
                if "." in raw:
                    raw, sub = raw.split(".", 1)
                rec.timestamp = _parse_timestamp(raw, sub)


def _time_info(records, use_windows: bool) -> dict:
    stamps = [r.timestamp for r in records]
    with_time = sum(t is not None for t in stamps)
    info = {"used": use_windows, "with_time": with_time, "total": len(records), "gap_seconds": TIME_GAP}
    if use_windows:
        info["windows"] = len(split_into_time_windows(stamps, TIME_GAP))
    return info


def _run_variant(s: dict, mode: str, threshold: float, records, use_windows: bool, quality_cache: dict,
                 step, lo: float, hi: float) -> dict:
    """One version of the pipeline: features -> grouping -> quality scores. Progress goes from lo to hi.

    The quality measurements (sharpness, exposure, faces, smiles, eyes) do not depend on the grouping, so they
    are computed in a second thread WHILE BEiT extracts the features and the clustering runs: the CPU work
    (decoding, RetinaFace) of one part overlaps with the GPU work of the other, and the total time is about the
    longer of the two instead of their sum. The groups are scored after both have finished.
    """
    sdir = s["dir"]
    cfg = MODES[mode]
    ab = cfg.get("absorb") or {}
    absorb_thr = float(ab["distance_threshold"]) if ab.get("enabled") else None
    span = hi - lo
    paths = [r.path for r in records]
    total = len(records)

    # ---- face/quality analysis in its own thread
    q = {"done": 0, "phase": "features", "error": None}

    def on_image():
        q["done"] += 1
        d = q["done"]
        if q["phase"] == "features":       # BEiT is still working: this part of the bar is shared with it
            frac, what = 0.10 + 0.40 * d / total, "استخراج ویژگی‌ها و تحلیل چهره"
        else:                              # only the face analysis is left
            frac, what = 0.50 + 0.40 * d / total, "تحلیل چهره و کیفیت"
        step(lo + frac * span, f"{cfg['label']}: {what} ({d}/{total})…")

    def quality_worker():
        try:
            prepare_images(paths, on_image, quality_cache)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the main thread after join()
            traceback.print_exc()
            q["error"] = exc

    qthread = threading.Thread(target=quality_worker, name="quality", daemon=True)
    step(lo + 0.02 * span, f"{cfg['label']}: بارگذاری مدل… (بار اول کمی طول می‌کشد)")
    qthread.start()

    with _model_lock:
        extractor = get_extractor(mode)

        step(lo + 0.10 * span, f"{cfg['label']}: استخراج ویژگی‌های تصاویر…")
        # The cache lives in this session's folder (one sub-folder per model), so sessions never mix.
        feats = extract_with_cache(extractor, paths, str(sdir / "cache"))

        step(lo + 0.50 * span, f"{cfg['label']}: گروه‌بندی بر اساس شباهت…")
        labels = np.array(group_images(
            records, feats, use_windows, TIME_GAP, cfg["linkage"], threshold, absorb_thr, int(ab.get("max_size", 2))))

    q["phase"] = "quality"
    step(lo + 0.55 * span, f"{cfg['label']}: تحلیل چهره و کیفیت ({q['done']}/{total})…")
    qthread.join()
    if q["error"] is not None:
        raise q["error"]

    by_label: dict = {}
    for rec, label in zip(records, labels):
        by_label.setdefault(int(label), []).append((int(Path(rec.path).stem), str(rec.path)))

    step(lo + 0.92 * span, f"{cfg['label']}: محاسبهٔ امتیاز نهایی…")
    groups = []
    for members in sorted(by_label.values(), key=lambda m: min(i for i, _ in m)):
        members = sorted(members)
        all_metrics = score_group([path for _, path in members], None, quality_cache)   # everything is cached now
        scores = combine_group(all_metrics)
        images = []
        for (idx, _path), metrics, score in zip(members, all_metrics, scores):
            images.append({
                "index": idx,                       # same order as the files in the UI
                "name": s["names"].get(idx, str(idx)),
                "score": score,
                "recommended": False,
                "metrics": metrics,
            })
        max(images, key=lambda im: im["score"])["recommended"] = True
        groups.append({"id": len(groups) + 1, "images": images})
    return {**mode_info(mode), "groups": groups}


def _run_job(s: dict, threshold: float, mode: str):
    job, sdir = s["job"], s["dir"]
    img_dir = sdir / "images"

    def step(progress, label):
        # Two threads report progress (features/grouping and face analysis); the bar must never go backwards.
        if progress >= job["progress"]:
            job["progress"], job["label"] = progress, label

    try:
        step(0.03, "آماده‌سازی تصاویر…")
        records = build_records(str(img_dir))
        _fill_timestamps(s, records)
        # Photos with capture times -> time windows, clustering inside every window.
        # Photos without them -> one clustering over all photos.
        use_windows = should_use_time_windows([r.timestamp for r in records], MIN_TIME_FRACTION)
        time_info = _time_info(records, use_windows)
        print(f"[time] {time_info}")
        quality_cache: dict = {}
        variant = _run_variant(s, mode, threshold, records, use_windows, quality_cache, step, 0.05, 0.98)

        face_err = face_status()
        # "scoring" = the default (equal) weights and the scoring rules; the page uses them to re-rank the photos
        # instantly when the user changes how much each criterion counts (no new analysis needed).
        job["result"] = {"variant": variant, "mode": mode, "threshold": threshold, "total": len(records), "time": time_info,
                         "scoring": scoring_info(),
                         "warnings": [f"تشخیص چهره غیرفعال است: {face_err}"] if face_err else []}
        job["progress"], job["label"], job["state"] = 1.0, ("تمام شد" if not face_err else "تمام شد (تشخیص چهره غیرفعال است)"), "done"

    except Exception as exc:  # shown in the UI; the full traceback goes to the terminal
        traceback.print_exc()
        job["error"], job["state"] = f"{type(exc).__name__}: {exc}", "error"
    finally:
        shutil.rmtree(img_dir, ignore_errors=True)   # the images are not needed any more


# ---------------- serving ----------------
def serve(host: str = "127.0.0.1", port: int = PORT) -> None:
    """Blocking. Uses waitress (a production WSGI server with a thread pool, much steadier behind
    a tunnel than Flask's development server) and falls back to Flask's server if it is missing."""
    try:
        import waitress
    except ImportError:
        print("[server] waitress is not installed; using Flask's development server "
              "(pip install waitress for a steadier server)")
    else:
        try:
            print(f"[server] waitress listening on http://{host}:{port}")
            waitress.serve(app, host=host, port=port, threads=8, channel_timeout=300, ident="bestshot")
            return
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print("[server] waitress failed; falling back to Flask's development server")
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    _err = face_status()
    print("Face analysis (RetinaFace + CLIP smile + ViT eyes):", "enabled" if _err is None else f"disabled -> {_err}")
    for _m in MODES:
        _i = mode_info(_m)
        print(f"Grouping: {_i['model']} + {_i['clustering']} ({_i['linkage']} linkage)"
              + (f" + Absorb (<= {_i['absorb_max_size']} images, threshold {_i['absorb_threshold']})" if _i["absorb"] else ""))
    print(f"Default clustering threshold: {DEFAULT_THRESHOLD}")
    print(f"BestShot is ready at http://127.0.0.1:{PORT}  |  device: {device_info()['name']}")
    serve("127.0.0.1", PORT)
