@echo off
setlocal EnableExtensions EnableDelayedExpansion
title JARVIS - One-Click Launcher

set "BAT_SELF=%~f0"
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"

set "BACKEND_DIR=%ROOT%\jarvis-studio-backend"
set "GUI_DIR=%ROOT%\jarvis-studio-gui"
set "FORCE_BROWSER=0"
set "NO_OPEN=0"
set "PASSTHROUGH="

:parse_args
if "%~1"=="" goto after_args
if /I "%~1"=="--browser" (
    set "FORCE_BROWSER=1"
) else if /I "%~1"=="--no-open" (
    set "NO_OPEN=1"
) else (
    set PASSTHROUGH=!PASSTHROUGH! "%~1"
)
shift
goto parse_args
:after_args

:: Ensure Node.js, uv, and Cargo are discoverable if installed in standard locations
where npm >nul 2>&1
if errorlevel 1 (
    for %%D in ("D:\Program Files\nodejs" "%ProgramFiles%\nodejs" "C:\Program Files\nodejs" "%LocalAppData%\Programs\nodejs") do (
        if exist "%%~D\npm.cmd" set "PATH=%%~D;!PATH!"
    )
)
where uv >nul 2>&1
if errorlevel 1 (
    if exist "%USERPROFILE%\.local\bin\uv.exe" set "PATH=%USERPROFILE%\.local\bin;!PATH!"
)
where cargo >nul 2>&1
if errorlevel 1 (
    if exist "%USERPROFILE%\.cargo\bin\cargo.exe" set "PATH=%USERPROFILE%\.cargo\bin;!PATH!"
)

where npm >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js / npm was not found on PATH.
    echo Please install Node.js 18+ and run Start-JARVIS.bat again.
    if "%JARVIS_NO_PAUSE%"=="" pause
    exit /b 1
)

:: Locate or bootstrap backend Python virtual environment
set "PY="
if exist "%BACKEND_DIR%\.venv\Scripts\python.exe" set "PY=%BACKEND_DIR%\.venv\Scripts\python.exe"
if not defined PY if exist "%BACKEND_DIR%\.venv-build\Scripts\python.exe" set "PY=%BACKEND_DIR%\.venv-build\Scripts\python.exe"

if not defined PY (
    echo [Setup] Creating backend Python virtual environment...
    where uv >nul 2>&1
    if not errorlevel 1 (
        uv venv "%BACKEND_DIR%\.venv" --python 3.12
        if errorlevel 1 uv venv "%BACKEND_DIR%\.venv"
    ) else (
        where python >nul 2>&1
        if errorlevel 1 (
            echo [ERROR] Neither uv nor Python was found on PATH.
            echo Please install Python 3.11+ or uv and run Start-JARVIS.bat again.
            if "%JARVIS_NO_PAUSE%"=="" pause
            exit /b 1
        )
        python -m venv "%BACKEND_DIR%\.venv"
    )
    if not exist "%BACKEND_DIR%\.venv\Scripts\python.exe" (
        echo [ERROR] Failed to create backend virtual environment.
        if "%JARVIS_NO_PAUSE%"=="" pause
        exit /b 1
    )
    set "PY=%BACKEND_DIR%\.venv\Scripts\python.exe"
    echo [Setup] Installing core backend packages...
    set "CORE_PKGS=websockets httpx cryptography rfc8785 google-auth numpy psutil pillow fpdf2 pypdf jsonschema pyaudio openwakeword onnxruntime edge-tts pyttsx3 pygame piper-tts qrcode mss pycaw comtypes send2trash playwright pygetwindow pyperclip uiautomation pyautogui"
    where uv >nul 2>&1
    if not errorlevel 1 (
        uv pip install --python "!PY!" !CORE_PKGS!
    ) else (
        "!PY!" -m pip install !CORE_PKGS!
    )
    if errorlevel 1 (
        echo [WARN] Some optional packages failed to install; continuing with available modules.
    )
)

:: Bootstrap frontend dependencies if missing
if not exist "%GUI_DIR%\node_modules" (
    echo [Setup] Installing frontend dependencies ^(first run only^)...
    pushd "%GUI_DIR%"
    call npm install
    set "NPM_ERR=!errorlevel!"
    popd
    if not "!NPM_ERR!"=="0" (
        echo [ERROR] npm install failed in jarvis-studio-gui.
        if "%JARVIS_NO_PAUSE%"=="" pause
        exit /b 1
    )
)

:: Decide whether Tauri desktop mode (start.py) or Web HUD mode is available
set "USE_TAURI=0"
if "%FORCE_BROWSER%"=="0" (
    where cargo >nul 2>&1
    if not errorlevel 1 (
        set "USE_TAURI=1"
    ) else if exist "%GUI_DIR%\src-tauri\target\release\jarvis-studio-gui.exe" (
        "!PY!" -c "import os, pathlib, sys; gui=pathlib.Path(os.environ['GUI_DIR']); b=gui/'src-tauri/target/release/jarvis-studio-gui.exe'; srcs=[p for d in ('src','src-tauri/src') if (gui/d).exists() for p in (gui/d).rglob('*') if p.is_file()]; sys.exit(0 if srcs and max(p.stat().st_mtime for p in srcs) > b.stat().st_mtime else 1)"
        if errorlevel 1 set "USE_TAURI=1"
    )
)

if "%USE_TAURI%"=="1" (
    echo [JARVIS] Launching full Tauri Desktop App via start.py...
    "!PY!" "%ROOT%\start.py" %PASSTHROUGH%
    set "RC=!errorlevel!"
    if not "!RC!"=="0" if "%JARVIS_NO_PAUSE%"=="" pause
    exit /b !RC!
)

echo [JARVIS] Launching full Backend + Web HUD ^(http://localhost:1420^)...
set "JARVIS_LAUNCHER_BAT=%BAT_SELF%"
set "JARVIS_PY_EXE=!PY!"
set "JARVIS_NO_OPEN=%NO_OPEN%"

"!PY!" -c "import os, pathlib; p = pathlib.Path(os.environ['JARVIS_LAUNCHER_BAT']); body = p.read_text(encoding='utf-8').rsplit(':: === JARVIS_PYTHON_RUNNER ===', 1)[1].lstrip('\r\n'); exec(compile(body, str(p), 'exec'), {'__name__': '__main__', '__file__': str(p)})"
set "RC=!errorlevel!"
if not "!RC!"=="0" if "%JARVIS_NO_PAUSE%"=="" pause
exit /b !RC!

goto :eof
:: === JARVIS_PYTHON_RUNNER ===
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(os.environ["ROOT"]).resolve()
BACKEND_DIR = ROOT / "jarvis-studio-backend"
GUI_DIR = ROOT / "jarvis-studio-gui"
PY_EXE = os.environ["JARVIS_PY_EXE"]
NO_OPEN = os.environ.get("JARVIS_NO_OPEN", "0") == "1"
HUD_URL = "http://localhost:1420"
PORTS = {8765: ("backend", ("main.py", "run_backend")), 1420: ("frontend dev server", ("vite",))}


def _port_open(port: int) -> bool:
    for host in ("127.0.0.1", "localhost"):
        try:
            with socket.create_connection((host, port), timeout=0.4):
                return True
        except OSError:
            pass
    return False


def _free_stale_ports() -> None:
    try:
        import psutil
    except ImportError:
        return
    killed_pids: set[int] = set()
    for conn in psutil.net_connections(kind="tcp"):
        if conn.status != psutil.CONN_LISTEN or not conn.laddr:
            continue
        port = conn.laddr.port
        if port not in PORTS or not conn.pid or conn.pid in killed_pids:
            continue
        what, markers = PORTS[port]
        try:
            proc = psutil.Process(conn.pid)
            cmdline = " ".join(proc.cmdline()).lower()
            if any(m in cmdline for m in markers) or str(ROOT).lower() in cmdline:
                print(f"[Setup] Stopping previous JARVIS {what} on port {port} (PID {conn.pid})...", flush=True)
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(conn.pid)], capture_output=True)
                killed_pids.add(conn.pid)
            else:
                raise SystemExit(
                    f"[ERROR] Port {port} ({what}) is already in use by PID {conn.pid}: {cmdline}"
                )
        except psutil.Error:
            pass

    if killed_pids:
        deadline = time.monotonic() + 5.0
        while any(_port_open(p) for p in PORTS) and time.monotonic() < deadline:
            time.sleep(0.15)


def _stream(proc: subprocess.Popen, prefix: str) -> None:
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            print(f"{prefix} {line}", end="", flush=True)
    except Exception:
        pass


def _kill_tree(proc: subprocess.Popen | None, name: str) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        proc.wait(timeout=4)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    print(f"{name} stopped.", flush=True)


def main() -> int:
    _free_stale_ports()
    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm_cmd:
        print("[ERROR] npm executable not found.", file=sys.stderr)
        return 1

    ws_token = os.environ.get("JARVIS_WS_TOKEN") or secrets.token_urlsafe(32)
    backend_env = {
        **os.environ,
        "JARVIS_WS_TOKEN": ws_token,
        "JARVIS_APP_ROOT_PID": str(os.getpid()),
        "PYTHONUNBUFFERED": "1",
    }
    gui_env = {
        **backend_env,
        "VITE_JARVIS_WS_TOKEN": ws_token,
        "JARVIS_SKIP_BACKEND_SPAWN": "1",
    }

    print(f"[JARVIS] Starting backend on ws://127.0.0.1:8765 ...", flush=True)
    backend = subprocess.Popen(
        [PY_EXE, "main.py"],
        cwd=str(BACKEND_DIR),
        env=backend_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    print(f"[JARVIS] Starting HUD server on {HUD_URL} ...", flush=True)
    frontend = subprocess.Popen(
        [npm_cmd, "run", "dev"],
        cwd=str(GUI_DIR),
        env=gui_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    for proc, tag in ((backend, "[backend]"), (frontend, "[hud]    ")):
        threading.Thread(target=_stream, args=(proc, tag), daemon=True).start()

    try:
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            if backend.poll() is not None:
                print(f"[ERROR] Backend exited early with code {backend.returncode}.", flush=True)
                return backend.returncode or 1
            if frontend.poll() is not None:
                print(f"[ERROR] HUD dev server exited early with code {frontend.returncode}.", flush=True)
                return frontend.returncode or 1
            if _port_open(8765) and _port_open(1420):
                break
            time.sleep(0.25)
        else:
            print("[ERROR] Timed out waiting for JARVIS backend/HUD ports (8765 / 1420).", flush=True)
            return 1

        print(f"\n[JARVIS] Ready at {HUD_URL}", flush=True)
        print("[JARVIS] Keep this window open while using JARVIS. Press Ctrl+C to stop.\n", flush=True)
        if not NO_OPEN:
            try:
                os.startfile(HUD_URL)
            except OSError:
                import webbrowser
                webbrowser.open(HUD_URL)

        while True:
            b_rc = backend.poll()
            f_rc = frontend.poll()
            if b_rc is not None:
                print(f"[JARVIS] Backend exited (code {b_rc}); shutting down HUD.", flush=True)
                return b_rc
            if f_rc is not None:
                print(f"[JARVIS] HUD server exited (code {f_rc}); shutting down backend.", flush=True)
                return f_rc
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[JARVIS] Stopping...", flush=True)
        return 0
    finally:
        _kill_tree(frontend, "[hud]")
        _kill_tree(backend, "[backend]")


if __name__ == "__main__":
    raise SystemExit(main())
