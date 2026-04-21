"""
최초 실행 전 한 번만 실행하세요.
모델 파일 다운로드 + 패키지 설치 여부를 확인합니다.

    python setup.py
"""
import sys, urllib.request, hashlib
from pathlib import Path

BASE_DIR = Path(__file__).parent

MODELS = [
    {
        "name":  "aesthetic_predictor.pth",
        "url":   "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac%2Blogos%2Bava1-l14-linearMSE.pth",
        "size":  "~3.6MB",
    },
]

REQUIRED_PACKAGES = [
    "torch", "clip", "deepface", "imagehash",
    "sklearn", "cv2", "PIL", "flask", "numpy", "mediapipe",
]


def check_packages():
    print("\n[1] 패키지 확인")
    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            __import__(pkg)
            print(f"  ✓ {pkg}")
        except ImportError:
            print(f"  ✗ {pkg}  ← 미설치")
            missing.append(pkg)
    if missing:
        print(f"\n  미설치 패키지가 있습니다. 아래 명령으로 설치하세요:")
        print(f"  pip install -r requirements.txt")
        print(f"\n  ※ torch는 CUDA 버전에 맞게 별도 설치 필요:")
        print(f"  https://pytorch.org/get-started/locally/")
    else:
        print("  모든 패키지 정상")
    return not missing


def check_models():
    print("\n[2] 모델 파일 확인")
    all_ok = True
    for m in MODELS:
        path = BASE_DIR / m["name"]
        if path.exists():
            print(f"  ✓ {m['name']} ({path.stat().st_size / 1024 / 1024:.1f}MB)")
        else:
            print(f"  ✗ {m['name']}  ← 없음 ({m['size']}) — 다운로드 시도 중...")
            try:
                urllib.request.urlretrieve(m["url"], path,
                    reporthook=lambda b, bs, t: print(f"\r    {b*bs/1024:.0f}KB / {t/1024:.0f}KB", end="", flush=True))
                print(f"\r  ✓ {m['name']} 다운로드 완료")
            except Exception as e:
                print(f"\r  ✗ 다운로드 실패: {e}")
                print(f"     수동 다운로드: {m['url']}")
                print(f"     저장 위치: {path}")
                all_ok = False
    return all_ok


def check_gpu():
    print("\n[3] GPU 확인")
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"  ✓ GPU 사용 가능: {name} ({vram:.1f}GB VRAM)")
        else:
            print("  △ GPU 없음 — CPU 모드로 실행됩니다 (속도 느림)")
    except ImportError:
        print("  ✗ torch 미설치 — GPU 확인 불가")


if __name__ == "__main__":
    print("=" * 50)
    print("  Photo Selector 설치 확인")
    print("=" * 50)
    pkg_ok    = check_packages()
    model_ok  = check_models()
    check_gpu()
    print("\n" + "=" * 50)
    if pkg_ok and model_ok:
        print("  ✅ 준비 완료!  →  python app.py")
    else:
        print("  ⚠ 위 오류를 해결한 후 다시 실행하세요")
    print("=" * 50)
