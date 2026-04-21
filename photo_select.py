"""
select.py — 씬 선택 결과를 바탕으로 상위 N장 선별

scene_selection.json 형식 (gallery_all.html 에서 저장):
  { scene_id: "__exclude__" }  ← 씬 제외
  { scene_id: [path, ...] }    ← 씬 내 사진 교체 (선택 반영)

scene_selection.json 없으면 전체 씬 중 상위 N장 자동 선별.
"""

import sys, os, shutil, pickle, json
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR       = Path(__file__).parent
CACHE_FILE     = BASE_DIR / "pipeline_cache.pkl"
OUTPUT_DIR     = BASE_DIR / "선별_300장_v5"
GALLERY_FILE   = BASE_DIR / "gallery.html"

SELECTION_CANDIDATES = [
    BASE_DIR / "scene_selection.json",
    BASE_DIR / "선별_300장_v5" / "scene_selection.json",
    Path.home() / "Downloads" / "scene_selection.json",
]

N_FINAL = 300


# ── 갤러리 템플릿 (photo_selector.py 와 동일) ─────────────────────────────────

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
.st    b { color: #aaa; }
.st-s  b { color: #4ade80; }
.st-e  b { color: #f87171; }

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
  flex: 1; overflow-y: auto; padding: 10px;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(145px, 1fr));
  gap: 7px; align-content: start;
}
.lcard {
  position: relative; border-radius: 7px; overflow: hidden;
  aspect-ratio: 1; cursor: pointer; background: #1a1a1a;
  border: 2px solid transparent; transition: transform .1s, border-color .1s;
}
.lcard:hover   { transform: scale(1.04); }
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
  <span class="key-hint" id="nav-hint">← → 방향키</span>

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
      <img class="mitem-thumb" src="file:///${mem.path}" onerror="this.style.opacity='.2'">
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
  document.getElementById('prev-img').src          = `file:///${m.path}`;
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
  if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { e.preventDefault(); go(1);  }
  if (e.key === 'ArrowLeft'  || e.key === 'ArrowUp')   { e.preventDefault(); go(-1); }
});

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
      <img loading="lazy" src="file:///${s.ai_pick}" onerror="this.style.opacity='.2'">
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
  si = idx; pmi = 0;
  setMode('nav');
}

function quickExcl(sid) {
  if (fb[sid] === '__exclude__') delete fb[sid];
  else                           fb[sid] = '__exclude__';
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
  alert(`${SAVE_FILE} 저장 완료!\n제외: ${nExcl}씬 | 수정: ${nSel}건`);
}

// ── Init ─────────────────────────────────────────────────────────────────────
setMode(mode);
</script>
</body>
</html>"""


def generate_gallery(scenes: list, output_path: Path,
                     save_filename: str = "feedback.json",
                     default_list: bool = False):
    import json as _json
    data = []
    for s in scenes:
        data.append({
            "scene_id": s["scene_id"],
            "ai_pick":  s["ai_pick"].replace("\\", "/"),
            "score":    round(s["score"], 4),
            "members": [
                {"path": m["path"].replace("\\","/"), "name": m["name"], "score": round(m["score"],4)}
                for m in s["members"]
            ],
        })
    html = (GALLERY_TEMPLATE
            .replace("__TOTAL__",         str(len(scenes)))
            .replace("__SCENES_JSON__",   _json.dumps(data, ensure_ascii=False))
            .replace("__SAVE_FILENAME__",  save_filename)
            .replace("__DEFAULT_LIST__",   "true" if default_list else "false"))
    output_path.write_text(html, encoding="utf-8")
    print(f"  → {output_path.name} 생성 완료 ({len(scenes)}개 씬)")


def load_cache():
    if not CACHE_FILE.exists():
        print(f"캐시 파일이 없습니다: {CACHE_FILE}")
        print("먼저 photo_selector.py 를 실행하세요.")
        sys.exit(1)
    with open(CACHE_FILE, "rb") as f:
        cache = pickle.load(f)
    if "all_scenes" not in cache:
        print("캐시가 구버전 형식입니다. photo_selector.py 를 다시 실행하세요.")
        sys.exit(1)
    return cache


def load_scene_selection():
    for fp in SELECTION_CANDIDATES:
        if fp.exists():
            print(f"  씬 선택 파일: {fp}")
            with open(fp, encoding="utf-8") as f:
                raw = json.load(f)
            return {int(k): v for k, v in raw.items()}
    print("  scene_selection.json 없음 → 전체 씬 중 상위 선별")
    return {}


def apply_selection(all_scenes: list, selection: dict, n_final: int) -> list:
    """
    selection: {scene_id: "__exclude__" | [path, ...]}
    반환: 상위 n_final 씬 목록 (제외 씬 건너뜀, 선택 반영)
    """
    selected = []
    for scene in all_scenes:
        if len(selected) >= n_final:
            break
        sid = scene["scene_id"]
        val = selection.get(sid)
        if val == "__exclude__":
            continue
        entry = dict(scene)
        if isinstance(val, list) and val:
            entry["ai_pick"] = val[0].replace("\\", "/")
        selected.append(entry)

    n_excl = sum(1 for v in selection.values() if v == "__exclude__")
    n_swap = sum(1 for v in selection.values() if isinstance(v, list) and v)
    print(f"  제외: {n_excl}씬 | 교체: {n_swap}씬 | 최종 선별: {len(selected)}씬")
    return selected


def main():
    print("=" * 60)
    print("  Photo Select — 씬 선택 반영 + 상위 N장 선별")
    print("=" * 60)

    cache      = load_cache()
    all_scenes = cache["all_scenes"]
    print(f"\n전체 씬: {len(all_scenes)}개")

    print("\n[씬 선택 파일 로드]")
    selection  = load_scene_selection()

    print(f"\n[선별] 상위 {N_FINAL}씬 추출")
    selected   = apply_selection(all_scenes, selection, N_FINAL)

    print(f"\n[저장] {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    copied = 0
    for i, scene in enumerate(selected, 1):
        src = Path(scene["ai_pick"])
        if src.exists():
            shutil.copy2(src, OUTPUT_DIR / f"{i:03d}_{src.name}")
            copied += 1
        else:
            print(f"  경고: 파일 없음 → {scene['ai_pick']}")
        if i % 50 == 0:
            print(f"  복사 중... {i}/{len(selected)}", flush=True)
    print(f"  복사 완료: {copied}장")

    print(f"\n[갤러리 생성] gallery.html")
    generate_gallery(selected, GALLERY_FILE,
                     save_filename="feedback.json",
                     default_list=False)

    print(f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
선별 완료: {len(selected)}씬 / {copied}장 복사
결과 폴더: {OUTPUT_DIR}
갤러리:    {GALLERY_FILE.name}

다음 단계:
  1. gallery.html 브라우저로 열기
  2. 씬 내 사진 교체 → [💾 저장] → feedback.json
  3. feedback.json 을 이 폴더에 복사
  4. python refine.py 실행 → 선별_300장_refined/
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━""")


if __name__ == "__main__":
    main()
