"""Railway-safe entrypoint: reads $PORT in Python (no shell expansion), runs a fast preflight,
then starts uvicorn. The preflight only fails on things that make the app impossible to run;
missing ML packages or weights are warnings because OpenCV fallbacks still work."""
import importlib
import os
import sys


def preflight():
    ok = True
    for mod in ("cv2", "numpy", "fastapi", "uvicorn"):
        try:
            m = importlib.import_module(mod)
            print(f"[preflight] {mod} {getattr(m, '__version__', '')} OK", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[preflight] FATAL: {mod} missing ({e})", flush=True)
            ok = False
    for mod in ("torch", "ultralytics"):
        try:
            m = importlib.import_module(mod)
            print(f"[preflight] {mod} {getattr(m, '__version__', '')} OK", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[preflight] WARNING: {mod} unavailable ({e}); OpenCV fallbacks only", flush=True)
    if ok:
        try:
            from app.main import app  # noqa: F401
            paths = {getattr(r, "path", "") for r in app.routes}
            need = {"/", "/health", "/ws/live", "/ws/stream", "/api/upload", "/api/selftest"}
            missing = need - paths
            if missing:
                print(f"[preflight] FATAL: routes missing {missing}", flush=True)
                ok = False
            else:
                print(f"[preflight] {len(paths)} routes registered OK", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[preflight] FATAL: cannot import app ({type(e).__name__}: {e})", flush=True)
            ok = False
    return ok


if __name__ == "__main__":
    if not preflight():
        sys.exit(1)
    import uvicorn
    port = int(os.environ.get("PORT", "8080"))
    print(f"[sentinel] listening on 0.0.0.0:{port}", flush=True)
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, workers=1, log_level="info",
                ws_ping_interval=20, ws_ping_timeout=60, timeout_keep_alive=30)
