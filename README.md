# Photo Selector

AI가 사진을 자동으로 분석하고 씬별로 그룹화하여 최적의 사진 선별을 도와주는 웹앱입니다.

> **주의** — 로컬 전용 도구입니다. `app.py`는 `127.0.0.1`에만 바인딩되므로 외부 네트워크에 노출하지 마세요.

## 주요 기능

- **씬 자동 그룹화** — 비슷한 연속 촬영을 하나의 씬으로 묶어 중복 검토를 줄입니다
- **AI 품질 평가** — 구도, 미적 점수, 얼굴 선명도, 표정을 종합한 점수 자동 산출
- **촬영 시간순 정렬** — EXIF 메타데이터 기준으로 시간 순서대로 표시
- **브라우저 기반 UI** — 설치 없이 `python app.py` 한 줄로 실행

## 요구 사항

- Python 3.10 이상
- NVIDIA GPU 권장 (CUDA 12.x) — CPU로도 실행 가능하나 분석 시간이 깁니다

## 설치

### 1. 패키지 설치

```bash
# GPU 사용 시 — CUDA 버전에 맞는 torch를 먼저 설치
# https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 나머지 패키지
pip install -r requirements.txt
```

### 2. 모델 파일 다운로드 및 설치 확인

```bash
python setup.py
```

`✅ 준비 완료!` 메시지가 나오면 설치 완료입니다.

## 실행

```bash
python app.py
```

브라우저에서 **http://localhost:5000** 이 자동으로 열립니다.

## 사용법

| 단계 | 설명 |
|---|---|
| **1. 폴더 선택** | 📂 버튼으로 사진 폴더 선택 → ▶ 분석 시작 |
| **2. AI 분석** | 자동 진행. 진행 로그 실시간 확인 |
| **3. 씬 검토** | 불필요한 씬 ✕ 제외. 원하는 사진 직접 선택 가능 |
| **4. 내보내기** | ✅ 최종 선별 → 저장 폴더 지정 → 복사 완료 |

> 캐시가 있으면 **📋 캐시 불러오기**로 분석 없이 바로 검토 시작 가능

자세한 내용은 **[사용설명서.md](사용설명서.md)** 참고

## 단축키 (씬 뷰)

| 키 | 동작 |
|---|---|
| `←` `→` | 이전 / 다음 씬 |
| `↑` `↓` | 현재 씬 내 다른 사진 |

## 파일 구조

```
photo-selector/
├── app.py                  ← 웹앱 (이것만 실행)
├── photo_selector.py       ← AI 분석 엔진
├── photo_select.py         ← 씬 선별 스크립트 (CLI 고급 사용)
├── refine.py               ← 피드백 반영 스크립트 (CLI 고급 사용)
├── setup.py                ← 설치 확인 및 모델 다운로드
├── requirements.txt        ← 패키지 목록
├── aesthetic_predictor.pth ← AI 미적 평가 모델 (setup.py로 다운로드)
├── templates/
│   └── index.html          ← 웹 UI
└── thumbnails/             ← 갤러리 썸네일 (자동 생성)
```

## 설정 변경

`photo_selector.py` 상단에서 조정할 수 있습니다.

```python
SCENE_THRESHOLD = 0.95   # 씬 묶음 기준 (높을수록 세밀하게 분리)
BATCH_SIZE      = 128    # GPU 배치 크기 (VRAM 부족 시 64로 낮춤)
THUMB_SIZE      = 300    # 썸네일 크기 (px)
```

| `SCENE_THRESHOLD` 값 | 결과 |
|---|---|
| `0.97` | 매우 유사한 사진만 같은 씬으로 묶음 (씬 수 많아짐) |
| `0.95` | 기본값 — 연속 촬영을 하나의 씬으로 |
| `0.90` | 느슨하게 묶음 (씬 수 줄어듦) |

## 문제 해결

| 증상 | 해결 |
|---|---|
| 사진이 안 보임 | `file://` 로 열지 말고 `http://localhost:5000` 으로 접속 |
| `aesthetic_predictor.pth` 없음 | `python setup.py` 실행 |
| CUDA out of memory | `BATCH_SIZE = 64` 로 낮추고 재실행 |
| 분석이 너무 오래 걸림 | 두 번째 실행부터는 📋 캐시 불러오기 사용 |
| 씬이 너무 크게 묶임 | `SCENE_THRESHOLD` 값을 높임 (예: `0.97`) |
| 씬이 너무 잘게 쪼개짐 | `SCENE_THRESHOLD` 값을 낮춤 (예: `0.90`) |

## 라이선스

MIT License
