"""Windows one-click launcher for Video Similarity Studio V4.2 (FastAPI + Vite)."""

import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.resolve()
BACKEND_ENTRY = "backend.main:app"
FRONTEND_DIR = PROJECT_DIR / "frontend"
VENV_PYTHON = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"
HEALTH_URL = "http://127.0.0.1:8000/api/health"
VITE_URL = "http://localhost:5173"

if not VENV_PYTHON.exists():
    print(f"找不到虛擬環境 Python：{VENV_PYTHON}")
    sys.exit(1)

if not (PROJECT_DIR / "backend" / "main.py").exists():
    print("找不到 backend/main.py")
    sys.exit(1)

if not FRONTEND_DIR.exists():
    print("找不到 frontend 資料夾")
    sys.exit(1)

backend_cmd = f'"{VENV_PYTHON}" -m uvicorn {BACKEND_ENTRY} --host 127.0.0.1 --port 8000'
frontend_cmd = "npm run dev"

print("[🚀] 開啟後端 FastAPI 伺服器 (http://127.0.0.1:8000)...")
subprocess.Popen(f'start "Video Similarity Backend" cmd /k {backend_cmd}', cwd=str(PROJECT_DIR), shell=True)

print("[🌱] 開啟前端 Vite 介面 (http://localhost:5173)...")
subprocess.Popen(f'start "Video Similarity Frontend" cmd /k {frontend_cmd}', cwd=str(FRONTEND_DIR), shell=True)

for url in (HEALTH_URL, VITE_URL):
    print(f"等待服務就緒 {url}")
    for _ in range(60):
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    break
        except OSError:
            pass
        time.sleep(0.5)
    else:
        sys.exit(f"服務無法連線 {url}，請檢查啟動視窗中的錯誤訊息。")

webbrowser.open(VITE_URL)
print("Video Similarity Studio V4.2 服務已啟動完畢！")
