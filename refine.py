"""
refine.py v5 — 씬 기반 피드백 반영 재선별

feedback.json 형식:
  { "scene_id": "path/to/preferred.jpg" }   ← 씬 내 사진 교체
  { "scene_id": "__exclude__" }              ← 씬 전체 제외 (다음 순위 씬으로 대체)

scene_id 는 gallery.html 의 씬 번호 (0 = 최고점수 씬)
"""

import sys, os, shutil, pickle, json
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR      = Path(__file__).parent
CACHE_FILE    = BASE_DIR / "pipeline_cache.pkl"
FEEDBACK_FILE = BASE_DIR / "feedback.json"
OUTPUT_DIR    = BASE_DIR / "선별_300장_refined"
GALLERY_FILE  = BASE_DIR / "gallery_refined.html"

N_FINAL = 300


# ── 유틸 ──────────────────────────────────────────────────────────────────────

def load_cache():
    if not CACHE_FILE.exists():
        print(f"캐시 파일이 없습니다: {CACHE_FILE}")
        print("먼저 photo_selector.py 를 실행하세요.")
        sys.exit(1)
    with open(CACHE_FILE, "rb") as f:
        cache = pickle.load(f)
    # v5 캐시 여부 확인
    if "all_scenes" not in cache:
        print("캐시가 v4 형식입니다. photo_selector.py 를 다시 실행하세요.")
        sys.exit(1)
    return cache


def load_feedback():
    candidates = [
        FEEDBACK_FILE,
        BASE_DIR / "선별_300장_v5" / "feedback.json",
        Path.home() / "Downloads" / "feedback.json",
    ]
    for fp in candidates:
        if fp.exists():
            print(f"  피드백 파일: {fp}")
            with open(fp, encoding="utf-8") as f:
                return json.load(f)
    print("feedback.json 을 찾을 수 없습니다.")
    print(f"gallery.html 에서 저장 후 {BASE_DIR} 에 복사하세요.")
    sys.exit(1)


# ── 핵심 로직 ─────────────────────────────────────────────────────────────────

def apply_scene_feedback(all_scenes: list, feedback: dict, n_final: int) -> list:
    """
    all_scenes: 전체 씬 목록 (score 내림차순, scene_id = 인덱스)
    feedback:   {int(scene_id): [path, ...] | "__exclude__"}
    반환: 최종 선별 path 리스트 (n_final 기준, 다중 선택으로 증감 가능)
    """
    # feedback key 를 int 로 통일
    fb = {}
    for k, v in feedback.items():
        try:
            fb[int(k)] = v
        except (ValueError, TypeError):
            pass

    swapped_count  = 0
    excluded_count = 0
    selected = []
    fill_ptr = n_final

    for scene in all_scenes[:n_final]:
        sid = scene["scene_id"]
        val = fb.get(sid)

        if val == "__exclude__":
            excluded_count += 1
            # reserve pool 에서 다음 비제외 씬으로 채움
            while fill_ptr < len(all_scenes):
                fill_scene = all_scenes[fill_ptr]
                fill_ptr += 1
                fill_val = fb.get(fill_scene["scene_id"])
                if fill_val == "__exclude__":
                    excluded_count += 1
                    continue
                if isinstance(fill_val, list) and fill_val:
                    selected.extend(fill_val)
                    swapped_count += 1
                else:
                    selected.append(fill_scene["ai_pick"])
                break

        elif isinstance(val, list) and val:
            # 다중 선택: 선택된 모든 사진 포함
            selected.extend(val)
            swapped_count += 1

        else:
            # AI 추천 유지
            selected.append(scene["ai_pick"])

    print(f"  교체/다중선택: {swapped_count}건 | 제외: {excluded_count}건 | 최종: {len(selected)}장")
    return selected


# ── 결과 갤러리 (읽기 전용, 씬 패널 없음) ─────────────────────────────────────

REFINED_GALLERY_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>최종 선별 갤러리</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #1a1a1a; color: #eee; font-family: 'Segoe UI', sans-serif; }
  header {
    position: sticky; top: 0; z-index: 10; background: #111;
    padding: 10px 20px; display: flex; align-items: center; gap: 14px;
    border-bottom: 1px solid #2d2d2d;
  }
  h1 { font-size: 1rem; }
  .total { font-size: 0.82rem; color: #94a3b8; }
  .gallery {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 8px; padding: 12px;
  }
  .card {
    position: relative; border-radius: 8px; overflow: hidden;
    aspect-ratio: 1; background: #222;
    transition: transform .12s;
  }
  .card:hover { transform: scale(1.025); }
  .card img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .card-info {
    position: absolute; bottom: 0; left: 0; right: 0;
    background: linear-gradient(transparent, rgba(0,0,0,.8));
    padding: 20px 7px 7px;
    display: flex; justify-content: space-between;
    opacity: 0; transition: opacity .18s;
  }
  .card:hover .card-info { opacity: 1; }
  .score { font-size: 0.72rem; color: #fbbf24; font-weight: 700; }
  .fname { font-size: 0.68rem; color: #aaa; max-width: 60%; overflow: hidden;
           text-overflow: ellipsis; white-space: nowrap; }
  .idx {
    position: absolute; top: 5px; left: 5px;
    background: rgba(0,0,0,.6); color: #ccc;
    font-size: 0.65rem; padding: 2px 6px; border-radius: 4px;
    pointer-events: none;
  }
</style>
</head>
<body>
<header>
  <h1>✅ 최종 선별 갤러리</h1>
  <span class="total">__TOTAL__장 (피드백 반영)</span>
</header>
<div class="gallery">
__CARDS__
</div>
</body>
</html>"""


def generate_refined_gallery(selected_paths: list, output_path: Path):
    cards = []
    for i, p_str in enumerate(selected_paths, 1):
        p     = Path(p_str)
        fpath = p_str.replace("\\", "/")
        cards.append(
            f'<div class="card">'
            f'<img src="file:///{fpath}" loading="lazy" onerror="this.style.background=\'#333\'">'
            f'<span class="idx">{i}</span>'
            f'<div class="card-info">'
            f'<span class="fname">{p.name}</span>'
            f'</div></div>'
        )
    html = REFINED_GALLERY_TEMPLATE \
        .replace("__TOTAL__", str(len(selected_paths))) \
        .replace("__CARDS__", "\n".join(cards))
    output_path.write_text(html, encoding="utf-8")
    print(f"  → {output_path.name} 생성 완료")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Photo Refine v5 — 씬 피드백 반영 재선별")
    print("=" * 60)

    cache    = load_cache()
    feedback = load_feedback()

    all_scenes = cache["all_scenes"]
    print(f"\n전체 씬: {len(all_scenes)}개 | 피드백: {len(feedback)}건")

    if not feedback:
        print("피드백이 비어있습니다.")
        print("gallery.html 에서 사진을 교체하거나 씬을 제외한 후 저장하세요.")
        sys.exit(0)

    # 피드백 요약 출력
    fb_int = {int(k): v for k, v in feedback.items() if k.isdigit()}
    n_swap = sum(1 for v in fb_int.values() if v != "__exclude__")
    n_excl = sum(1 for v in fb_int.values() if v == "__exclude__")
    print(f"  교체 요청: {n_swap}건 | 제외 요청: {n_excl}건")

    print("\n[1단계] 씬 피드백 반영")
    selected = apply_scene_feedback(all_scenes, feedback, N_FINAL)

    print(f"\n[저장] {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    for i, src_str in enumerate(selected, 1):
        src = Path(src_str)
        if src.exists():
            shutil.copy2(src, OUTPUT_DIR / f"{i:03d}_{src.name}")
        else:
            print(f"  경고: 파일 없음 → {src_str}")
        if i % 50 == 0:
            print(f"  복사 중... {i}/{len(selected)}", flush=True)

    print("\n[갤러리 생성]")
    generate_refined_gallery(selected, GALLERY_FILE)

    print(f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
재선별 완료: {len(selected)}장
결과 폴더: {OUTPUT_DIR}
갤러리:    {GALLERY_FILE.name}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━""")


if __name__ == "__main__":
    main()
