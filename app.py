"""
Photo Selector 웹앱 — 단일 서버
실행: python app.py
브라우저: http://localhost:5000
"""
import sys, os, json, shutil, threading, pickle, queue, subprocess
from pathlib import Path
from flask import Flask, render_template, jsonify, request, Response, send_file

BASE_DIR   = Path(__file__).parent
CACHE_FILE = BASE_DIR / "pipeline_cache.pkl"

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))

# /file/ 라우트에서 접근을 허용할 루트 경로 집합
# 파이프라인 실행 또는 캐시 로드 시 소스 폴더가 동적으로 추가됨
_allowed_roots: set[Path] = {BASE_DIR / "thumbnails"}


def _allow_folder(folder: str):
    """폴더를 허용 목록에 추가 (파이프라인 실행 시 호출)."""
    p = Path(folder).resolve()
    if p.is_dir():
        _allowed_roots.add(p)


def _is_allowed_path(p: Path) -> bool:
    resolved = p.resolve()
    return any(
        resolved == root.resolve() or root.resolve() in resolved.parents
        for root in _allowed_roots
    )

_state = {
    "running": False,
    "log_q":   queue.Queue(),
    "scenes":  None,
    "error":   None,
}


# ── 파이프라인 ──────────────────────────────────────────────────────────────────

def _pipeline_thread(folder_path: str):
    cmd = [sys.executable, str(BASE_DIR / "photo_selector.py"), "--folder", folder_path]
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", bufsize=1, cwd=str(BASE_DIR),
        )
        for line in iter(proc.stdout.readline, ""):
            line = line.rstrip()
            if line:
                _state["log_q"].put(line)
        proc.wait()
        if proc.returncode == 0:
            _state["scenes"] = None  # 캐시에서 다시 로드
            _state["log_q"].put("__DONE__")
        else:
            _state["log_q"].put("__ERROR__")
    except Exception as e:
        _state["log_q"].put(f"오류: {e}")
        _state["log_q"].put("__ERROR__")
    finally:
        _state["running"] = False


def _load_scenes():
    """캐시에서 씬 로드 → 서버 URL 형태로 변환."""
    if not CACHE_FILE.exists():
        return None
    try:
        sys.path.insert(0, str(BASE_DIR))
        import photo_selector as ps

        with open(CACHE_FILE, "rb") as f:
            cache = pickle.load(f)
        all_scenes = cache["all_scenes"]
        if all_scenes:
            sample = all_scenes[0]["ai_pick"]
            _allow_folder(str(Path(sample).parent))
        scenes_sorted = sorted(all_scenes, key=lambda s: ps.get_exif_datetime(s["ai_pick"]))
        thumb_map = ps.generate_thumbnails(scenes_sorted)
        return _to_app_scenes(scenes_sorted, thumb_map)
    except Exception as e:
        print(f"캐시 로드 오류: {e}")
        return None


def _to_app_scenes(scenes, thumb_map):
    result = []
    for s in scenes:
        ap = s["ai_pick"].replace("\\", "/")
        at = thumb_map.get(ap, ap)
        result.append({
            "scene_id":          s["scene_id"],
            "ai_pick":           ap,
            "ai_pick_url":       f"/file/{ap}",
            "ai_pick_thumb_url": f"/file/{at}",
            "score":             round(s["score"], 4),
            "members": [{
                "path":      m["path"].replace("\\", "/"),
                "url":       f'/file/{m["path"].replace(chr(92), "/")}',
                "thumb_url": f'/file/{thumb_map.get(m["path"].replace(chr(92), "/"), m["path"].replace(chr(92), "/"))}',
                "name":      m["name"],
                "score":     round(m["score"], 4),
            } for m in s["members"]],
        })
    return result


# ── 라우트 ──────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", has_cache=CACHE_FILE.exists())


@app.route("/api/pick-folder")
def pick_folder():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        root.wm_attributes("-topmost", 1)
        path = filedialog.askdirectory(title="사진 폴더 선택")
        root.destroy()
        return jsonify({"path": path or ""})
    except Exception as e:
        return jsonify({"path": "", "error": str(e)})


@app.route("/api/pick-output-folder")
def pick_output_folder():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        root.wm_attributes("-topmost", 1)
        path = filedialog.askdirectory(title="저장 폴더 선택")
        root.destroy()
        return jsonify({"path": path or ""})
    except Exception as e:
        return jsonify({"path": "", "error": str(e)})


@app.route("/api/run-pipeline", methods=["POST"])
def run_pipeline():
    if _state["running"]:
        return jsonify({"error": "이미 실행 중입니다"}), 400
    folder = (request.json or {}).get("folder", "").strip()
    if not folder or not Path(folder).exists():
        return jsonify({"error": f"폴더를 찾을 수 없습니다: {folder}"}), 400

    while not _state["log_q"].empty():
        try: _state["log_q"].get_nowait()
        except: pass
    _state.update({"running": True, "error": None, "scenes": None})

    _allow_folder(folder)
    threading.Thread(target=_pipeline_thread, args=(folder,), daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/log-stream")
def log_stream():
    def gen():
        while True:
            try:
                msg = _state["log_q"].get(timeout=30)
                safe = msg.replace("\n", " ").replace("\r", "")
                yield f"data: {safe}\n\n"
                if msg in ("__DONE__", "__ERROR__"):
                    break
            except queue.Empty:
                yield "data: \n\n"
    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/scenes")
def get_scenes():
    if _state["scenes"] is None:
        _state["scenes"] = _load_scenes()
    return jsonify(_state["scenes"] or [])


@app.route("/api/export", methods=["POST"])
def export_photos():
    data       = request.json or {}
    out_folder = data.get("output_folder", "").strip()
    fb         = data.get("fb", {})

    if not out_folder:
        return jsonify({"error": "출력 폴더를 선택하세요"}), 400

    scenes = _state["scenes"] or _load_scenes() or []
    out = Path(out_folder)
    out.mkdir(parents=True, exist_ok=True)

    copied, skipped = 0, 0
    for s in scenes:
        sid = str(s["scene_id"])
        val = fb.get(sid)
        if val == "__exclude__":
            continue
        paths = val if isinstance(val, list) and val else [s["ai_pick"]]
        for p in paths:
            src = Path(p)
            if src.exists():
                shutil.copy2(src, out / src.name)
                copied += 1
            else:
                skipped += 1

    return jsonify({"ok": True, "copied": copied, "skipped": skipped, "output": str(out)})


@app.route("/file/<path:filepath>")
def serve_file(filepath):
    p = Path(filepath)
    if not _is_allowed_path(p):
        return "", 403
    if p.exists():
        return send_file(str(p))
    return "", 404


def _check_requirements():
    missing = []
    if not (BASE_DIR / "aesthetic_predictor.pth").exists():
        missing.append("aesthetic_predictor.pth 모델 파일 없음 → python setup.py 실행")
    try:
        import torch, clip, deepface, flask, cv2  # noqa
    except ImportError as e:
        missing.append(f"패키지 미설치: {e} → pip install -r requirements.txt")
    if missing:
        print("\n⚠ 실행 전 확인 필요:")
        for m in missing:
            print(f"  - {m}")
        print()


if __name__ == "__main__":
    _check_requirements()
    print("=" * 52)
    print("  Photo Selector 웹앱")
    print("  브라우저: http://localhost:5000")
    print("=" * 52)
    import webbrowser
    threading.Timer(1.2, lambda: webbrowser.open("http://localhost:5000")).start()
    app.run(host="127.0.0.1", debug=False, port=5000, threaded=True, use_reloader=False)
