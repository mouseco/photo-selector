"""
Photo Pipeline Selector v5 — 씬 그룹화 + 전체 씬 검토 갤러리 생성

실행 순서:
  1. python photo_selector.py  → 전체 씬 그룹화 → gallery_all.html
  2. gallery_all.html 열기     → 제외할 씬 표시 → scene_selection.json 저장
  3. python select.py          → 상위 300장 선별 → gallery.html
  4. gallery.html 열기         → 씬 내 사진 교체 → feedback.json 저장
  5. python refine.py          → 최종 선별_300장_refined/
"""

import os, sys, shutil, warnings, pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import cv2
from PIL import Image
import imagehash
import torch
import torch.nn as nn
import clip
from sklearn.preprocessing import normalize

# ── 설정 ─────────────────────────────────────────────────────────────────────
BASE_DIR          = Path(__file__).parent
CACHE_FILE        = BASE_DIR / "pipeline_cache.pkl"
GALLERY_ALL_FILE  = BASE_DIR / "gallery_all.html"   # 1단계: 전체 씬 검토
AESTHETIC_WEIGHTS = BASE_DIR / "aesthetic_predictor.pth"

HASH_THRESH     = 4
SCENE_THRESHOLD = 0.95
MAX_SCENE_SIZE  = 30
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE      = 128
WORKERS         = min(cpu_count(), 8)
THUMB_DIR       = BASE_DIR / "thumbnails"
THUMB_SIZE      = 300

EYE_OPEN_THRESH = 0.3
HAAR_EYE_PATH   = cv2.data.haarcascades + "haarcascade_eye.xml"
# ─────────────────────────────────────────────────────────────────────────────


class AestheticMLP(nn.Module):
    def __init__(self, input_size: int = 768):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024), nn.Dropout(0.2),
            nn.Linear(1024, 128),        nn.Dropout(0.2),
            nn.Linear(128, 64),          nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )
    def forward(self, x):
        return self.layers(x)


def load_aesthetic_predictor(weights_path, device):
    model = AestheticMLP(768)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval().to(device)
    return model


def collect_images(base: Path) -> list:
    skip = {
        "선별_300장_v5", "선별_300장_refined",
        "선별_300장_v4", "선별_300장_v3", "선별_300장_v2",
        "선별_300장", "선별_30장_최종",
    }
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    return [p for p in base.rglob("*")
            if p.suffix in exts and not any(s in str(p) for s in skip)]


def _hash_one(path_str):
    try:
        return str(imagehash.phash(Image.open(path_str).convert("RGB"))), path_str
    except Exception:
        return None, path_str


def dedup(paths: list) -> list:
    print(f"\n[1단계] Perceptual Hash 중복 제거 ({len(paths)}장, {WORKERS} workers)")
    hash_map, done = {}, 0
    with ProcessPoolExecutor(max_workers=WORKERS) as exe:
        futs = {exe.submit(_hash_one, str(p)): p for p in paths}
        for fut in as_completed(futs):
            h, ps = fut.result()
            done += 1
            if done % 500 == 0:
                print(f"  해싱 중... {done}/{len(paths)}", flush=True)
            if h:
                hash_map[ps] = imagehash.hex_to_hash(h)
    vp = [p for p in paths if str(p) in hash_map]
    vh = [hash_map[str(p)] for p in vp]
    groups, used = [], [False] * len(vp)
    for i in range(len(vp)):
        if used[i]: continue
        g = [vp[i]]; used[i] = True
        for j in range(i+1, len(vp)):
            if not used[j] and abs(vh[i]-vh[j]) <= HASH_THRESH:
                g.append(vp[j]); used[j] = True
        groups.append(g)
    kept = [max(g, key=lambda p: p.stat().st_size) for g in groups]
    print(f"  → {len(paths)}장 → {len(kept)}장 (중복 {len(paths)-len(kept)}장 제거)")
    return kept


def extract_clip_and_aesthetic(paths: list) -> tuple:
    print(f"\n[2단계] CLIP ViT-L/14 임베딩 + LAION Aesthetic Predictor ({DEVICE.upper()})")
    clip_model, preprocess = clip.load("ViT-L/14", device=DEVICE)
    clip_model.eval()
    aesthetic = load_aesthetic_predictor(AESTHETIC_WEIGHTS, DEVICE)
    features, aesthetic_scores, valid_paths = [], [], []
    for i in range(0, len(paths), BATCH_SIZE):
        batch = paths[i:i + BATCH_SIZE]
        if i % (BATCH_SIZE * 2) == 0:
            print(f"  처리 중... {i}/{len(paths)}", flush=True)
        imgs, idxs = [], []
        for j, p in enumerate(batch):
            try:
                imgs.append(preprocess(Image.open(p).convert("RGB")))
                idxs.append(j)
            except Exception:
                continue
        if not imgs: continue
        with torch.no_grad():
            tensor = torch.stack(imgs).to(DEVICE)
            feat   = clip_model.encode_image(tensor).float()
            feat_n = feat / feat.norm(dim=-1, keepdim=True)
            aes    = aesthetic(feat_n).squeeze(-1).cpu().numpy()
            feat_n = feat_n.cpu().numpy()
        for k, f, a in zip(idxs, feat_n, aes):
            features.append(f)
            aesthetic_scores.append(float(a))
            valid_paths.append(batch[k])
    print(f"  → {len(valid_paths)}장 완료 | Aesthetic 평균: {np.mean(aesthetic_scores):.2f}점")
    return valid_paths, np.array(features), np.array(aesthetic_scores)


def _eye_open_score(img_bgr, region):
    try:
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        ih, iw = img_bgr.shape[:2]
        roi = img_bgr[max(0, y+int(h*0.10)):min(ih, y+int(h*0.62)), max(0,x):min(iw,x+w)]
        if roi.size == 0: return 0.5
        eyes = cv2.CascadeClassifier(HAAR_EYE_PATH).detectMultiScale(
            cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 1.1, 3, minSize=(8,8))
        return min(1.0, len(eyes) / 2.0)
    except Exception:
        return 0.5


def _face_sharpness(img_bgr, region):
    try:
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        roi = img_bgr[max(0,y):y+h, max(0,x):x+w]
        if roi.size == 0: return 0.0
        return float(cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    except Exception:
        return 0.0


def run_face_analysis(paths: list) -> dict:
    from deepface import DeepFace
    print(f"\n[3단계] DeepFace + 눈 감음 감지 ({len(paths)}장)")
    img0 = cv2.imdecode(np.fromfile(str(paths[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    try:
        DeepFace.analyze(cv2.cvtColor(img0, cv2.COLOR_BGR2RGB),
                         actions=["emotion"], detector_backend="opencv",
                         enforce_detection=False, silent=True)
    except Exception:
        pass
    result, eye_closed = {}, 0
    for i, p in enumerate(paths):
        if i % 150 == 0:
            print(f"  분석 중... {i}/{len(paths)}", flush=True)
        try:
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
            r   = DeepFace.analyze(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                                   actions=["emotion"], detector_backend="opencv",
                                   enforce_detection=False, silent=True)
            em, region = r[0]["emotion"], r[0].get("region", {})
            has_face = region.get("w", 0) > 20
            if has_face:
                eye_s   = _eye_open_score(img, region)
                face_sh = _face_sharpness(img, region)
                emo_s   = (float(em.get("happy",0))*0.7 + float(em.get("neutral",0))*0.3) / 100.0
                if eye_s < EYE_OPEN_THRESH: eye_closed += 1
                result[str(p)] = {"has_face": True, "eye_score": eye_s,
                                  "face_sharp": face_sh, "emotion": emo_s,
                                  "face_conf": float(r[0].get("face_confidence", 0))}
            else:
                result[str(p)] = {"has_face": False}
        except Exception:
            result[str(p)] = {"has_face": False}
    fc = sum(1 for v in result.values() if v["has_face"])
    print(f"  → 얼굴 감지: {fc}장 | 눈 감음 예정 탈락: {eye_closed}장")
    return result


def _base_quality(path_str):
    try:
        img = cv2.imdecode(np.fromfile(path_str, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None: return 0.0
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        hist = cv2.calcHist([gray],[0],None,[256],[0,256]).flatten()
        hist /= hist.sum()
        penalty = float(hist[240:].sum() + hist[:16].sum())
        return max(blur * (1 - penalty * 2), 0.0)
    except Exception:
        return 0.0


def compute_scores(paths, face_data, aes_scores) -> np.ndarray:
    print(f"\n[4단계] 종합 품질 점수 계산")
    aes_min, aes_max = aes_scores.min(), aes_scores.max()
    aes_norm = (aes_scores - aes_min) / (aes_max - aes_min + 1e-6)
    scores = np.zeros(len(paths))
    zero_count = 0
    for i, p in enumerate(paths):
        fi  = face_data.get(str(p), {"has_face": False})
        aes = float(aes_norm[i])
        if not fi.get("has_face"):
            base = _base_quality(str(p))
            scores[i] = aes * 0.5 + min(1.0, np.log1p(base)/10.0) * 0.5
            continue
        eye_s = fi["eye_score"]
        face_sh_n = min(1.0, np.log1p(fi["face_sharp"]) / 10.0)
        scores[i] = aes*0.35 + eye_s*0.30 + face_sh_n*0.20 + fi["emotion"]*0.15
    print(f"  → 평균 점수: {scores.mean():.3f}")
    return scores


def group_scenes(paths, features, scores) -> dict:
    """Centroid 기반 그리디 클러스터링 — 체인 이슈 없음.

    각 사진을 기존 클러스터 centroid와 비교해 임계값 초과 시 합류.
    Union-Find 단일연결(single-linkage)의 체인 문제(A≈B, B≈C → A,C 다른 씬인데 합침)를 방지.
    """
    print(f"\n[5단계] 씬 그룹화 (Centroid 기반, 임계값 {SCENE_THRESHOLD})")
    n       = len(paths)
    feats_n = normalize(features)

    # 점수 높은 순으로 처리 (기준점을 품질 좋은 사진으로)
    order = sorted(range(n), key=lambda x: -scores[x])

    centroids = []  # list of np.ndarray (dim,)
    members_list = []  # list of [indices]

    print(f"  그룹화 중... ", end="", flush=True)
    for step, i in enumerate(order):
        fi = feats_n[i]
        if centroids:
            cent_mat = np.stack(centroids)          # (k, dim)
            sims     = cent_mat @ fi                # (k,)
            best_k   = int(np.argmax(sims))
            if sims[best_k] > SCENE_THRESHOLD:
                members_list[best_k].append(i)
                # centroid 업데이트 (이동 평균)
                m = len(members_list[best_k])
                centroids[best_k] = (centroids[best_k] * (m - 1) + fi) / m
                centroids[best_k] /= np.linalg.norm(centroids[best_k]) + 1e-8
                continue
        # 새 클러스터 생성
        centroids.append(fi.copy())
        members_list.append([i])
        if step % 500 == 0:
            print(f"{step}/{n} ", end="", flush=True)
    print(f"{n}/{n}")

    # MAX_SCENE_SIZE 초과 시 점수 상위만 유지
    groups = {}
    for gid, members in enumerate(members_list):
        if len(members) > MAX_SCENE_SIZE:
            members = sorted(members, key=lambda i: -scores[i])[:MAX_SCENE_SIZE]
        groups[gid] = members

    sizes   = [len(g) for g in groups.values()]
    n_multi = sum(1 for s in sizes if s > 1)
    print(f"  → {n}장 → {len(groups)}개 씬 그룹")
    print(f"     2장 이상: {n_multi}개 | 최대: {max(sizes)}장 | 평균: {sum(sizes)/len(sizes):.1f}장")
    return groups


def build_all_scenes(paths, scores, scene_groups) -> list:
    """전체 씬 목록 생성 (score 내림차순, scene_id = 인덱스)."""
    paths = list(paths)
    all_scenes = []
    for root, member_indices in scene_groups.items():
        member_indices_sorted = sorted(member_indices, key=lambda i: -scores[i])
        best_idx = member_indices_sorted[0]
        all_scenes.append({
            "ai_pick": str(paths[best_idx]).replace("\\", "/"),
            "score":   float(scores[best_idx]),
            "members": [
                {"path": str(paths[i]).replace("\\","/"), "name": paths[i].name, "score": float(scores[i])}
                for i in member_indices_sorted
            ],
        })
    all_scenes.sort(key=lambda s: -s["score"])
    for idx, scene in enumerate(all_scenes):
        scene["scene_id"] = idx
    multi_count = sum(1 for s in all_scenes if len(s["members"]) > 1)
    print(f"\n  전체 씬: {len(all_scenes)}개 | 대안 있는 씬: {multi_count}개")
    return all_scenes


# ── 갤러리 HTML 템플릿 (list view + nav view 겸용) ───────────────────────────
# __SAVE_FILENAME__ : 저장할 JSON 파일명
# __SCENES_JSON__   : 씬 데이터 JSON
# __TOTAL__         : 전체 씬 수
# __DEFAULT_LIST__  : 'true' → 목록 뷰가 기본, 'false' → 씬 뷰가 기본

GALLERY_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>Photo Scene Gallery</title>
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; overflow: hidden; }
body { background: #111; color: #ddd; font-family: 'Segoe UI', sans-serif; display: flex; flex-direction: column; }

header {
  flex-shrink: 0; background: #0c0c0c; border-bottom: 1px solid #1e1e1e;
  padding: 8px 14px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
}
.nav-grp { display: flex; align-items: center; gap: 6px; }
.nav-btn {
  padding: 5px 14px; border-radius: 6px; border: 1px solid #2d2d2d;
  background: #181818; color: #ccc; cursor: pointer; font-size: 0.82rem; font-weight: 600;
}
.nav-btn:hover:not(:disabled) { background: #252525; }
.nav-btn:disabled { opacity: 0.28; cursor: default; }
.scene-ctr { font-size: 0.82rem; color: #888; min-width: 78px; text-align: center; }
.key-hint  { font-size: 0.68rem; color: #383838; }

.stats { display: flex; gap: 12px; font-size: 0.76rem; }
.st    { color: #4a5568; }
.st b  { color: #aaa; }
.st-s b { color: #4ade80; }
.st-e b { color: #f87171; }

.hbtn { padding: 5px 12px; border-radius: 6px; border: none; cursor: pointer; font-size: 0.76rem; font-weight: 600; }
.hbtn-view { background: #1e293b; color: #94a3b8; border: 1px solid #334155; }
.hbtn-excl { background: #1c0f0f; color: #f87171; border: 1px solid #f8717128; }
.hbtn-excl.on { background: #0f1c0f; color: #4ade80; border-color: #4ade8028; }
.hbtn-save { background: #1d4ed8; color: #fff; }

/* ── Nav view ── */
.main { flex: 1; display: flex; overflow: hidden; }

.preview-col {
  flex: 1; display: flex; flex-direction: column;
  background: #090909; border-right: 1px solid #1a1a1a; overflow: hidden; min-width: 0;
}
.preview-wrap { flex: 1; display: flex; align-items: center; justify-content: center; overflow: hidden; }
.preview-wrap img { max-width: 100%; max-height: 100%; object-fit: contain; display: block; }
.preview-bar {
  flex-shrink: 0; padding: 6px 12px; background: #0c0c0c; border-top: 1px solid #1a1a1a;
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
}
.prev-name  { font-size: 0.7rem; color: #555; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
.prev-score { font-size: 0.72rem; color: #fbbf24; font-weight: 700; flex-shrink: 0; }
.sel-toggle { padding: 4px 11px; border-radius: 5px; border: 1px solid #2a2a2a; background: #181818; color: #888; cursor: pointer; font-size: 0.72rem; flex-shrink: 0; }
.sel-toggle.on { background: #0d2015; border-color: #4ade8044; color: #4ade80; }

.member-col { width: 250px; flex-shrink: 0; overflow-y: auto; background: #0a0a0a; }
.member-col::-webkit-scrollbar       { width: 4px; }
.member-col::-webkit-scrollbar-track { background: #0a0a0a; }
.member-col::-webkit-scrollbar-thumb { background: #202020; border-radius: 2px; }

.mitem { display: flex; align-items: stretch; border-bottom: 1px solid #141414; cursor: pointer; transition: background .08s; min-height: 70px; }
.mitem:hover          { background: #141414; }
.mitem.is-prev        { background: #0d1a2e; }
.mitem.is-sel         { background: #0c1f12; }
.mitem.is-prev.is-sel { background: #0d2015; }
.mitem-thumb { width: 70px; height: 70px; flex-shrink: 0; object-fit: cover; display: block; background: #1a1a1a; }
.mitem-info  { flex: 1; padding: 5px 8px; display: flex; flex-direction: column; justify-content: center; gap: 3px; overflow: hidden; min-width: 0; }
.mi-score { font-size: 0.68rem; color: #fbbf24; font-weight: 700; }
.mi-name  { font-size: 0.62rem; color: #555; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mi-tags  { display: flex; gap: 3px; flex-wrap: wrap; }
.tag { font-size: 0.55rem; font-weight: 700; padding: 1px 4px; border-radius: 3px; }
.tag-ai  { background: #3d2f0022; color: #fbbf24; border: 1px solid #fbbf2430; }
.tag-sel { background: #0d2015; color: #4ade80; border: 1px solid #4ade8030; }

/* ── List view ── */
.list-view {
  flex: 1; min-height: 0; overflow-y: auto; padding: 10px;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
  grid-auto-rows: 160px;
  gap: 8px; align-content: start;
}
.lcard {
  position: relative; border-radius: 7px; overflow: hidden;
  height: 160px; cursor: pointer; background: #1a1a1a;
  border: 2px solid transparent; transition: border-color .1s, box-shadow .1s;
}
.lcard:hover   { border-color: #555; box-shadow: 0 0 0 1px #555; }
.lcard.excl    { border-color: #f87171; opacity: 0.4; }
.lcard.modif   { border-color: #4ade80; }
.lcard img     { width: 100%; height: 100%; object-fit: cover; display: block; }
.lcard-foot    {
  position: absolute; bottom: 0; left: 0; right: 0;
  background: linear-gradient(transparent, rgba(0,0,0,.82));
  padding: 16px 5px 5px;
  display: flex; justify-content: space-between; align-items: flex-end;
  pointer-events: none;
}
.lc-score { font-size: 0.62rem; color: #fbbf24; font-weight: 700; }
.lc-tag   { font-size: 0.58rem; font-weight: 700; padding: 1px 4px; border-radius: 3px; }
.lc-excl  { background: rgba(239,68,68,.8); color: #fff; }
.lc-cnt   { background: rgba(0,0,0,.65); color: #94a3b8; }
.lc-sel   { background: rgba(74,222,128,.8); color: #111; }
.lcard-excl-btn {
  position: absolute; top: 4px; right: 4px;
  background: rgba(0,0,0,.6); color: #999; border: 1px solid #333;
  border-radius: 4px; padding: 2px 6px; font-size: 0.62rem;
  cursor: pointer; opacity: 0; transition: opacity .1s;
  pointer-events: all;
}
.lcard:hover .lcard-excl-btn { opacity: 1; }
.lcard.excl .lcard-excl-btn  { opacity: 1; color: #4ade80; border-color: #4ade8050; background: rgba(0,0,0,.7); }
</style>
</head>
<body>

<header>
  <div class="nav-grp" id="nav-controls">
    <button class="nav-btn" id="btn-prev" onclick="go(-1)">← 이전</button>
    <span class="scene-ctr" id="scene-ctr">1 / __TOTAL__</span>
    <button class="nav-btn" id="btn-next" onclick="go(1)">다음 →</button>
  </div>
  <span class="key-hint" id="nav-hint">← → 씬 이동 / ↑ ↓ 씬 내 사진</span>

  <div class="stats">
    <span class="st">씬 <b>__TOTAL__</b></span>
    <span class="st st-e">제외 <b id="st-excl">0</b></span>
    <span class="st st-s">선택 <b id="st-sel">0</b>장</span>
  </div>

  <button class="hbtn hbtn-view" id="btn-view" onclick="toggleView()">⊞ 전체 목록</button>
  <button class="hbtn hbtn-excl" id="btn-excl" onclick="toggleExcl()">씬 제외</button>
  <button class="hbtn hbtn-save" onclick="saveFb()">💾 저장 → __SAVE_FILENAME__</button>
</header>

<!-- Nav view -->
<div class="main" id="nav-view">
  <div class="preview-col">
    <div class="preview-wrap"><img id="prev-img" src="" onerror="this.style.opacity='.15'"></div>
    <div class="preview-bar">
      <span class="prev-name"  id="prev-name">—</span>
      <span class="prev-score" id="prev-score"></span>
      <button class="sel-toggle" id="sel-toggle" onclick="toggleSel()">선택</button>
    </div>
  </div>
  <div class="member-col" id="member-col"></div>
</div>

<!-- List view -->
<div class="list-view" id="list-view" style="display:none"></div>

<script>
const scenes       = __SCENES_JSON__;
const fb           = {};
const SAVE_FILE    = '__SAVE_FILENAME__';
const DEFAULT_LIST = __DEFAULT_LIST__;
let si   = 0;
let pmi  = 0;
let mode = DEFAULT_LIST ? 'list' : 'nav';

function getSel(sid)  { const v = fb[sid]; return (!v || v === '__exclude__') ? [] : v; }
function isExcl(sid)  { return fb[sid] === '__exclude__'; }
function totalSel() {
  return scenes.reduce((n, s) => {
    if (isExcl(s.scene_id)) return n;
    const sel = getSel(s.scene_id);
    return n + (sel.length > 0 ? sel.length : 1);
  }, 0);
}

// ── Nav view ───────────────────────────────────────────────────────────────

function renderNav() {
  const s   = scenes[si];
  const sid = s.scene_id;
  const sel = getSel(sid);
  const excl = isExcl(sid);
  document.getElementById('scene-ctr').textContent = `${si + 1} / ${scenes.length}`;
  document.getElementById('btn-prev').disabled     = (si === 0);
  document.getElementById('btn-next').disabled     = (si === scenes.length - 1);
  const eb = document.getElementById('btn-excl');
  eb.textContent = excl ? '↩ 제외 취소' : '씬 제외';
  eb.className   = 'hbtn hbtn-excl' + (excl ? ' on' : '');
  const m = s.members[pmi] || s.members[0];
  setPreview(m, sel);
  document.getElementById('member-col').innerHTML = s.members.map((mem, mi) => {
    const isAI  = mem.path === s.ai_pick;
    const isSel = sel.includes(mem.path);
    const isPv  = mi === pmi;
    let cls = 'mitem' + (isPv ? ' is-prev' : '') + (isSel ? ' is-sel' : '');
    return `<div class="${cls}" onclick="clickMember(${mi})" onmouseenter="hoverMember(${mi})">
      <img class="mitem-thumb" loading="lazy" src="file:///${mem.thumb || mem.path}" onerror="this.style.opacity='.2'">
      <div class="mitem-info">
        <span class="mi-score">★ ${mem.score.toFixed(3)}</span>
        <span class="mi-name">${mem.name}</span>
        <div class="mi-tags">
          ${isAI  ? '<span class="tag tag-ai">AI 추천</span>' : ''}
          ${isSel ? '<span class="tag tag-sel">✓ 선택</span>' : ''}
        </div>
      </div>
    </div>`;
  }).join('');
  updateStats();
}

function setPreview(m, sel) {
  const prevImg = document.getElementById('prev-img');
  prevImg.style.opacity = '';
  prevImg.src                                        = `file:///${m.path}`;
  document.getElementById('prev-name').textContent  = m.name;
  document.getElementById('prev-score').textContent = `★ ${m.score.toFixed(3)}`;
  const isSel = sel.includes(m.path);
  const tb = document.getElementById('sel-toggle');
  tb.textContent = isSel ? '✓ 선택 해제' : '이 사진 선택';
  tb.className   = 'sel-toggle' + (isSel ? ' on' : '');
}

function hoverMember(mi) {
  pmi = mi;
  const s = scenes[si];
  setPreview(s.members[mi], getSel(s.scene_id));
  document.querySelectorAll('.mitem').forEach((el, i) => el.classList.toggle('is-prev', i === mi));
}

function clickMember(mi) {
  const s    = scenes[si];
  const sid  = s.scene_id;
  const path = s.members[mi].path;
  let sel    = getSel(sid);
  if (sel.includes(path)) sel = sel.filter(p => p !== path);
  else                    sel = [...sel, path];
  if (sel.length === 0) delete fb[sid];
  else                  fb[sid] = sel;
  pmi = mi;
  renderNav();
  const items = document.querySelectorAll('.mitem');
  if (items[mi]) items[mi].scrollIntoView({ block: 'nearest' });
}

function toggleSel() { clickMember(pmi); }

function go(dir) {
  const next = si + dir;
  if (next < 0 || next >= scenes.length) return;
  si = next; pmi = 0;
  renderNav();
  document.getElementById('member-col').scrollTop = 0;
}

document.addEventListener('keydown', e => {
  if (mode !== 'nav') return;
  if (e.target.tagName === 'BUTTON' || e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight') { e.preventDefault(); go(1);  }
  if (e.key === 'ArrowLeft')  { e.preventDefault(); go(-1); }
  if (e.key === 'ArrowDown')  { e.preventDefault(); goMember(1);  }
  if (e.key === 'ArrowUp')    { e.preventDefault(); goMember(-1); }
});

function goMember(dir) {
  const members = scenes[si].members;
  const next = pmi + dir;
  if (next < 0 || next >= members.length) return;
  hoverMember(next);
  const items = document.querySelectorAll('.mitem');
  if (items[next]) items[next].scrollIntoView({ block: 'nearest' });
}

function toggleExcl() {
  const sid = scenes[si].scene_id;
  if (fb[sid] === '__exclude__') delete fb[sid];
  else                           fb[sid] = '__exclude__';
  renderNav();
}

// ── List view ──────────────────────────────────────────────────────────────

function renderList() {
  const lv = document.getElementById('list-view');
  lv.innerHTML = scenes.map((s, idx) => {
    const excl  = isExcl(s.scene_id);
    const sel   = getSel(s.scene_id);
    let cls = 'lcard' + (excl ? ' excl' : sel.length > 0 ? ' modif' : '');
    const tagHtml = excl
      ? '<span class="lc-tag lc-excl">제외</span>'
      : sel.length > 0
        ? `<span class="lc-tag lc-sel">${sel.length}선택</span>`
        : s.members.length > 1
          ? `<span class="lc-tag lc-cnt">${s.members.length}장</span>`
          : '';
    return `<div class="${cls}" id="lc-${s.scene_id}" onclick="listCardClick(${idx}, event)">
      <img loading="lazy" src="file:///${s.ai_pick_thumb || s.ai_pick}" onerror="this.style.opacity='.2'">
      <button class="lcard-excl-btn" onclick="event.stopPropagation();quickExcl(${s.scene_id})">${excl ? '↩' : '✕'}</button>
      <div class="lcard-foot">
        <span class="lc-score">★${s.score.toFixed(2)}</span>
        ${tagHtml}
      </div>
    </div>`;
  }).join('');
  updateStats();
}

function listCardClick(idx, e) {
  // click on card body (not excl btn) → go to nav view
  si = idx; pmi = 0;
  setMode('nav');
}

function quickExcl(sid) {
  if (fb[sid] === '__exclude__') delete fb[sid];
  else                           fb[sid] = '__exclude__';
  // update just this card without full re-render
  const card = document.getElementById('lc-' + sid);
  if (!card) return;
  const excl = isExcl(sid);
  card.className = 'lcard' + (excl ? ' excl' : '');
  const btn  = card.querySelector('.lcard-excl-btn');
  if (btn)  btn.textContent = excl ? '↩' : '✕';
  const foot = card.querySelector('.lcard-foot');
  if (foot) {
    const existingTag = foot.querySelector('.lc-tag');
    if (existingTag) existingTag.remove();
    if (excl) {
      const tag = document.createElement('span');
      tag.className = 'lc-tag lc-excl';
      tag.textContent = '제외';
      foot.appendChild(tag);
    }
  }
  updateStats();
}

// ── View toggle ─────────────────────────────────────────────────────────────

function setMode(m) {
  mode = m;
  const isNav  = mode === 'nav';
  document.getElementById('nav-view').style.display   = isNav  ? 'flex'  : 'none';
  document.getElementById('list-view').style.display  = isNav  ? 'none'  : 'grid';
  document.getElementById('nav-controls').style.display = isNav ? 'flex' : 'none';
  document.getElementById('nav-hint').style.display     = isNav ? ''     : 'none';
  document.getElementById('btn-excl').style.display     = isNav ? ''     : 'none';
  document.getElementById('btn-view').textContent = isNav ? '⊞ 전체 목록' : '← 씬 뷰';
  if (isNav) renderNav();
  else       renderList();
}

function toggleView() {
  setMode(mode === 'nav' ? 'list' : 'nav');
}

// ── Stats ────────────────────────────────────────────────────────────────────

function updateStats() {
  document.getElementById('st-excl').textContent = scenes.filter(s => isExcl(s.scene_id)).length;
  document.getElementById('st-sel').textContent  = totalSel();
}

// ── Save ─────────────────────────────────────────────────────────────────────

function saveFb() {
  const out = {};
  Object.entries(fb).forEach(([k, v]) => { out[parseInt(k)] = v; });
  const blob = new Blob([JSON.stringify(out, null, 2)], {type: 'application/json'});
  const a    = document.createElement('a');
  a.href     = URL.createObjectURL(blob);
  a.download = SAVE_FILE;
  a.click();
  const nExcl = Object.values(fb).filter(v => v === '__exclude__').length;
  const nSel  = Object.values(fb).filter(v => v !== '__exclude__').length;
  alert(`✅ ${SAVE_FILE} 저장 완료!\n제외: ${nExcl}씬 | 수정: ${nSel}건\n\n다음 단계:\n터미널에서 실행 →  python select.py`);
}

// ── Init ─────────────────────────────────────────────────────────────────────
setMode(mode);
</script>
</body>
</html>"""


def get_exif_datetime(path_str: str) -> str:
    """EXIF DateTimeOriginal 반환. 없으면 파일 수정시간, 실패 시 '9999:99:99 99:99:99'."""
    try:
        from PIL import Image as _Img
        exif = _Img.open(path_str)._getexif()
        if exif:
            dt = exif.get(36867) or exif.get(306)  # DateTimeOriginal / DateTime
            if dt:
                return str(dt)
    except Exception:
        pass
    try:
        import os
        mtime = os.path.getmtime(path_str)
        from datetime import datetime
        return datetime.fromtimestamp(mtime).strftime("%Y:%m:%d %H:%M:%S")
    except Exception:
        return "9999:99:99 99:99:99"


def generate_thumbnails(scenes: list) -> dict:
    """씬에 포함된 모든 사진의 300px 썸네일을 thumbnails/ 하위에 생성.
    반환: {원본 절대경로(str) → 썸네일 절대경로(str)}
    """
    from PIL import Image as PILImage
    THUMB_DIR.mkdir(parents=True, exist_ok=True)

    # 중복 없이 전체 경로 수집
    all_paths = set()
    for s in scenes:
        all_paths.add(s["ai_pick"])
        for m in s["members"]:
            all_paths.add(m["path"])

    thumb_map = {}
    done = 0
    print(f"  썸네일 생성 중 ({len(all_paths)}장)... ", end="", flush=True)
    for src_str in all_paths:
        src = Path(src_str)
        # thumbnails/<폴더명>/<파일명> 구조 유지
        rel = src.relative_to(BASE_DIR)
        try:
            rel = src.relative_to(BASE_DIR)
        except ValueError:
            rel = Path(src.parent.name) / src.name
        dst = THUMB_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                img = PILImage.open(src)
                icc = img.info.get("icc_profile")
                img.thumbnail((THUMB_SIZE, THUMB_SIZE), PILImage.LANCZOS)
                save_kw = {"quality": 82, "optimize": True}
                if icc:
                    save_kw["icc_profile"] = icc
                dst.parent.mkdir(parents=True, exist_ok=True)
                img.save(dst, "JPEG", **save_kw)
            except Exception:
                dst = src  # 실패 시 원본 사용
        thumb_map[src_str] = str(dst).replace("\\", "/")
        done += 1
        if done % 200 == 0:
            print(f"{done}/{len(all_paths)} ", end="", flush=True)
    print(f"{len(all_paths)}/{len(all_paths)} 완료")
    return thumb_map


def generate_gallery(scenes: list, output_path: Path,
                     save_filename: str = "feedback.json",
                     default_list: bool = False):
    import json
    thumb_map = generate_thumbnails(scenes)

    # EXIF 촬영시간 기준 정렬
    print("  촬영시간 정렬 중...")
    def scene_datetime(s):
        return get_exif_datetime(s["ai_pick"])
    scenes_sorted = sorted(scenes, key=scene_datetime)

    data = []
    for s in scenes_sorted:
        ai_pick = s["ai_pick"].replace("\\", "/")
        data.append({
            "scene_id":      s["scene_id"],
            "ai_pick":       ai_pick,
            "ai_pick_thumb": thumb_map.get(ai_pick, ai_pick),
            "score":         round(s["score"], 4),
            "members": [
                {
                    "path":  m["path"].replace("\\", "/"),
                    "thumb": thumb_map.get(m["path"].replace("\\", "/"), m["path"].replace("\\", "/")),
                    "name":  m["name"],
                    "score": round(m["score"], 4),
                }
                for m in s["members"]
            ],
        })
    html = (GALLERY_TEMPLATE
            .replace("__TOTAL__",         str(len(scenes)))
            .replace("__SCENES_JSON__",   json.dumps(data, ensure_ascii=False))
            .replace("__SAVE_FILENAME__",  save_filename)
            .replace("__DEFAULT_LIST__",   "true" if default_list else "false"))
    output_path.write_text(html, encoding="utf-8")
    print(f"  → {output_path.name} 생성 완료 ({len(scenes)}개 씬)")


def main():
    print("=" * 60)
    print("  Photo Pipeline Selector v5 — 씬 그룹화")
    print(f"  GPU: {'CUDA' if DEVICE=='cuda' else 'CPU'} | 씬 임계값: {SCENE_THRESHOLD}")
    print("=" * 60)

    # --folder 인자로 특정 하위 폴더만 처리 가능
    # 예: python photo_selector.py --folder 메인01
    folder_arg = None
    for i, arg in enumerate(sys.argv[1:], 1):
        if arg == "--folder" and i < len(sys.argv) - 1:
            folder_arg = sys.argv[i + 1]
    if folder_arg:
        p = Path(folder_arg)
        target_dir = p if p.is_absolute() else BASE_DIR / folder_arg
    else:
        target_dir = BASE_DIR
    if folder_arg:
        print(f"  대상 폴더: {folder_arg}")

    all_paths             = collect_images(target_dir)
    print(f"\n전체 이미지: {len(all_paths)}장 (중복 제거 없음)")
    valid_paths, feats, aes = extract_clip_and_aesthetic(all_paths)
    face_data             = run_face_analysis(valid_paths)
    scores                = compute_scores(valid_paths, face_data, aes)
    scene_groups          = group_scenes(valid_paths, feats, scores)
    all_scenes            = build_all_scenes(valid_paths, scores, scene_groups)

    print(f"\n[캐시] {CACHE_FILE} 저장 중...")
    with open(CACHE_FILE, "wb") as f:
        pickle.dump({
            "valid_paths": valid_paths,
            "features":    feats,
            "aes_scores":  aes,
            "face_data":   face_data,
            "scores":      scores,
            "all_scenes":  all_scenes,
        }, f)

    print("\n[갤러리 생성] gallery_all.html")
    generate_gallery(all_scenes, GALLERY_ALL_FILE,
                     save_filename="scene_selection.json",
                     default_list=True)

    print(f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
씬 그룹화 완료: {len(all_scenes)}개 씬

다음 단계:
  1. gallery_all.html 브라우저로 열기
  2. [전체 목록] 뷰에서 씬 전체 확인
  3. 제외할 씬의 [✕] 클릭 또는 씬 뷰에서 [씬 제외]
  4. [💾 저장] → scene_selection.json 다운로드
  5. scene_selection.json 을 이 폴더에 복사
  6. python select.py 실행 → 상위 N장 선별
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━""")


if __name__ == "__main__":
    if "--regen-gallery" in sys.argv:
        # 캐시에서 씬 로드 후 썸네일 생성 + 갤러리만 재빌드 (빠름)
        print("[캐시 로드] pipeline_cache.pkl")
        with open(CACHE_FILE, "rb") as f:
            cache = pickle.load(f)
        all_scenes = cache["all_scenes"]
        print(f"  → {len(all_scenes)}개 씬 로드 완료")
        print("\n[갤러리 재생성] gallery_all.html")
        generate_gallery(all_scenes, GALLERY_ALL_FILE,
                         save_filename="scene_selection.json",
                         default_list=True)
    else:
        main()
