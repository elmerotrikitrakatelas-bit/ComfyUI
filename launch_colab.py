#!/usr/bin/env python3
"""
Fooocus-style first-run launcher for ComfyUI (Wan 2.2 Remix v3.0 I2V GGUF on Colab T4).

On run:
  1. Installs Python dependencies for ComfyUI and custom nodes (with live output).
  2. Downloads any missing models with a live progress bar (size, %, MB/s, ETA).
  3. Starts ComfyUI `main.py` (defaults to `--lowvram` for T4).

Usage:
  python launch_colab.py
  python launch_colab.py --listen 0.0.0.0 --port 8188 --lowvram
  python launch_colab.py --setup-only
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CUSTOM_NODES_DIR = BASE_DIR / "custom_nodes"

# Models required by user/default/workflows/Wan2.2_Remix_v3_I2V_T4_GGUF.json
REQUIRED_MODELS = [
    {
        "name": "Wan 2.2 Remix v3.0 I2V High (Q3_K_M)",
        "civitai_url": "https://civitai.red/api/download/models/2780280?fileId=2666526",
        "url": "https://huggingface.co/BigDannyPt/Wan-2.2-Remix-GGUF/resolve/main/I2V/v3.0/High/wan22RemixT2VI2V_i2vHighV30-Q3_K_M.gguf",
        "dest": MODELS_DIR / "unet" / "wan22RemixT2VI2V_i2vHighV30-Q3_K_M.gguf",
    },
    {
        "name": "Wan 2.2 Remix v3.0 I2V Low (Q3_K_M)",
        "civitai_url": "https://civitai.red/api/download/models/2780181?fileId=2666411",
        "url": "https://huggingface.co/BigDannyPt/Wan-2.2-Remix-GGUF/resolve/main/I2V/v3.0/Low/wan22RemixT2VI2V_i2vLowV30-Q3_K_M.gguf",
        "dest": MODELS_DIR / "unet" / "wan22RemixT2VI2V_i2vLowV30-Q3_K_M.gguf",
    },
    {
        "name": "UMT5-XXL Text Encoder (GGUF Q4_K_M)",
        "url": "https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q4_K_M.gguf",
        "dest": MODELS_DIR / "text_encoders" / "umt5-xxl-encoder-Q4_K_M.gguf",
    },
    {
        "name": "Wan 2.1 VAE (wan_2.1_vae.safetensors)",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
        "dest": MODELS_DIR / "vae" / "wan_2.1_vae.safetensors",
    },
    {
        "name": "CLIP Vision H (clip_vision_h.safetensors)",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors",
        "dest": MODELS_DIR / "clip_vision" / "clip_vision_h.safetensors",
    },
]

# Custom nodes included in this repo whose requirements should be installed
CUSTOM_NODE_NAMES = [
    "ComfyUI-GGUF",
    "ComfyUI-KJNodes",
    "rgthree-comfy",
    "ComfyUI-VideoHelperSuite",
    "comfyui-frame-interpolation",
]


def _format_bytes(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} PB"


def _format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds == float("inf"):
        return "--:--"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def run_pip_install(req_file: Path, label: str) -> None:
    print(f"\n[SETUP] Installing dependencies: {label} ({req_file.name})", flush=True)
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(req_file), "--upgrade-strategy", "only-if-needed"]
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"[WARN] pip exited with code {result.returncode} for {label}. Continuing...", flush=True)


def _requirements_fingerprint() -> str:
    main_req = BASE_DIR / "requirements.txt"
    if not main_req.exists():
        return "none"
    return hashlib.sha256(main_req.read_bytes()).hexdigest()[:16]


def install_all_dependencies(force: bool = False) -> None:
    marker = BASE_DIR / ".colab_deps_installed"
    fp = _requirements_fingerprint()
    if marker.exists() and not force:
        if marker.read_text(encoding="utf-8").strip() == fp:
            print("[SETUP] Dependencies already installed (delete .colab_deps_installed to reinstall).", flush=True)
            return
        print("[SETUP] requirements.txt changed -> reinstalling dependencies...", flush=True)

    print("=" * 68, flush=True)
    print("  Step 1/2: Installing ComfyUI & Custom Node Dependencies", flush=True)
    print("=" * 68, flush=True)

    main_req = BASE_DIR / "requirements.txt"
    if main_req.exists():
        run_pip_install(main_req, "ComfyUI Core")

    for name in CUSTOM_NODE_NAMES:
        node_dir = CUSTOM_NODES_DIR / name
        if not node_dir.exists():
            print(f"[WARN] Custom node folder not found: {node_dir}", flush=True)
            continue
        req = node_dir / "requirements.txt"
        if not req.exists():
            # Fallback for comfyui-frame-interpolation
            no_cupy = node_dir / "requirements-no-cupy.txt"
            if no_cupy.exists():
                req = no_cupy
        if req.exists():
            run_pip_install(req, name)
        else:
            print(f"[SETUP] No requirements file for {name}, skipping.", flush=True)

    marker.write_text(f"{fp}\n", encoding="utf-8")
    print("\n[SETUP] All dependencies processed.", flush=True)


def download_file_with_progress(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[MODEL] Already present: {dest.name} ({_format_bytes(dest.stat().st_size)})", flush=True)
        return

    part = dest.with_suffix(dest.suffix + ".part")
    resume_pos = part.stat().st_size if part.exists() else 0

    headers = {"User-Agent": "ComfyUI-Colab-Launcher/1.0"}
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"

    req = urllib.request.Request(url, headers=headers)
    print(f"\n[DOWNLOAD] {label}", flush=True)
    print(f"           -> {dest}", flush=True)
    if resume_pos > 0:
        print(f"           Resuming from {_format_bytes(resume_pos)}", flush=True)

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            if status == 200 and resume_pos > 0:
                resume_pos = 0
                mode = "wb"
            elif status == 206:
                mode = "ab"
            else:
                mode = "wb"

            content_len = resp.headers.get("Content-Length")
            total = (int(content_len) + resume_pos) if content_len else 0
            downloaded = resume_pos
            start = time.monotonic()
            last_draw = 0.0
            chunk_size = 1024 * 1024  # 1 MiB

            with open(part, mode) as out:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)

                    now = time.monotonic()
                    if now - last_draw >= 0.25 or (total and downloaded >= total):
                        elapsed = max(now - start, 1e-6)
                        speed = (downloaded - resume_pos) / elapsed
                        if total > 0:
                            pct = min(downloaded / total * 100.0, 100.0)
                            bar_len = 28
                            filled = int(bar_len * pct / 100.0)
                            bar = "#" * filled + "-" * (bar_len - filled)
                            eta = (total - downloaded) / speed if speed > 0 else float("inf")
                            line = (
                                f"\r  [{bar}] {pct:5.1f}%  "
                                f"{_format_bytes(downloaded)}/{_format_bytes(total)}  "
                                f"{_format_bytes(speed)}/s  ETA {_format_eta(eta)}"
                            )
                        else:
                            line = f"\r  Downloaded {_format_bytes(downloaded)}  {_format_bytes(speed)}/s"
                        print(line, end="", flush=True)
                        last_draw = now

        print("", flush=True)
        part.replace(dest)
        print(f"[MODEL] Finished: {dest.name} ({_format_bytes(dest.stat().st_size)})", flush=True)

    except urllib.error.HTTPError as e:
        print(f"\n[ERROR] HTTP {e.code} downloading {label}: {url}", flush=True)
        raise
    except Exception as e:
        print(f"\n[ERROR] Failed downloading {label}: {e}", flush=True)
        raise


def _get_secret(name: str) -> str:
    """Read a secret from environment variables or Google Colab Secrets (when run via %run)."""
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        from google.colab import userdata
        secret = userdata.get(name)
        if secret:
            print(f"[SECRET] Loaded {name} from Google Colab Secrets.", flush=True)
            return secret.strip()
    except Exception:
        pass
    return ""


def download_all_models() -> None:
    print("\n" + "=" * 68, flush=True)
    print("  Step 2/2: Checking & Downloading Required Models", flush=True)
    print("=" * 68, flush=True)

    civitai_token = _get_secret("CIVITAI_TOKEN")
    if civitai_token:
        print("[MODEL] CIVITAI_TOKEN detected -> using Civitai for Wan 2.2 High/Low.", flush=True)
    else:
        print("[MODEL] CIVITAI_TOKEN not set -> using Hugging Face fallback for Wan 2.2 High/Low.", flush=True)

    for idx, item in enumerate(REQUIRED_MODELS, start=1):
        label = f"[{idx}/{len(REQUIRED_MODELS)}] {item['name']}"
        url = item["url"]
        if civitai_token and item.get("civitai_url"):
            sep = "&" if "?" in item["civitai_url"] else "?"
            url = f"{item['civitai_url']}{sep}token={civitai_token}"
        download_file_with_progress(url, item["dest"], label)

    print("\n[MODEL] All required models are ready.", flush=True)


def _get_port(comfy_args: list[str]) -> int:
    for i, arg in enumerate(comfy_args):
        if arg == "--port" and i + 1 < len(comfy_args):
            try:
                return int(comfy_args[i + 1])
            except ValueError:
                pass
        elif arg.startswith("--port="):
            try:
                return int(arg.split("=", 1)[1])
            except ValueError:
                pass
    return 8188


def _ensure_cloudflared() -> str | None:
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    if sys.platform != "linux":
        print("[SHARE] Auto cloudflared tunnel is only supported on Linux/Colab.", flush=True)
        return None

    deb_path = BASE_DIR / "cloudflared-linux-amd64.deb"
    if deb_path.exists():
        print(f"[SHARE] Installing {deb_path.name}...", flush=True)
        subprocess.run(["dpkg", "-i", str(deb_path)], check=False)
        existing = shutil.which("cloudflared")
        if existing:
            return existing

    bin_path = Path("/usr/local/bin/cloudflared")
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    print("[SHARE] Downloading cloudflared binary...", flush=True)
    try:
        download_file_with_progress(url, bin_path, "cloudflared-linux-amd64")
        bin_path.chmod(0o755)
        return str(bin_path)
    except Exception as e:
        print(f"[WARN] Could not install cloudflared: {e}", flush=True)
        return None


def start_cloudflare_tunnel(port: int) -> subprocess.Popen | None:
    cf = _ensure_cloudflared()
    if not cf:
        return None

    print(f"[SHARE] Starting public Cloudflare tunnel for http://127.0.0.1:{port} ...", flush=True)
    proc = subprocess.Popen(
        [cf, "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    url_pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

    def _watch_tunnel() -> None:
        printed = False
        assert proc.stdout is not None
        for line in proc.stdout:
            if not printed:
                m = url_pattern.search(line)
                if m:
                    printed = True
                    public_url = m.group(0)
                    print("\n" + "=" * 68, flush=True)
                    print(f"  PUBLIC URL (share): {public_url}", flush=True)
                    print("=" * 68 + "\n", flush=True)

    threading.Thread(target=_watch_tunnel, daemon=True).start()
    return proc


def start_ngrok_tunnel(port: int) -> bool:
    """Start an ngrok tunnel using NGROK_AUTHTOKEN env var (or existing ngrok.yml)."""
    try:
        from pyngrok import ngrok, exception as ngrok_exc
    except ImportError:
        print("[SHARE] pyngrok not installed. Run without .colab_deps_installed or with --force-deps.", flush=True)
        return False

    token = _get_secret("NGROK_AUTHTOKEN")
    if token:
        try:
            ngrok.set_auth_token(token)
        except ngrok_exc.PyngrokNgrokError as e:
            if "already set" not in str(e).lower():
                print(f"[SHARE] Warning setting ngrok token: {e}", flush=True)
    else:
        print("[SHARE] NGROK_AUTHTOKEN not found; trying existing ngrok.yml config...", flush=True)

    try:
        ngrok.kill()
        public_url = ngrok.connect(port).public_url
    except Exception as e:
        print(f"[SHARE] Could not start ngrok tunnel: {e}", flush=True)
        print("[SHARE] Pass NGROK_AUTHTOKEN from Colab Secrets or use --share-cf for Cloudflare.", flush=True)
        return False

    print("\n" + "=" * 68, flush=True)
    print(f"  PUBLIC URL (ngrok): {public_url}", flush=True)
    print("=" * 68 + "\n", flush=True)
    return True


def main() -> int:
    raw_args = sys.argv[1:]
    setup_only = "--setup-only" in raw_args
    force_deps = "--force-deps" in raw_args
    no_share = "--no-share" in raw_args
    explicit_share = "--share" in raw_args
    share_cf = "--share-cf" in raw_args
    comfy_args = [
        a for a in raw_args
        if a not in ("--setup-only", "--force-deps", "--share", "--share-cf", "--no-share")
    ]

    use_ngrok = explicit_share and not no_share and not share_cf
    use_cf = share_cf and not no_share

    install_all_dependencies(force=force_deps)
    download_all_models()

    if setup_only:
        print("\n[DONE] Setup complete (--setup-only). Skipping ComfyUI launch.", flush=True)
        return 0

    if not any(a in comfy_args for a in ("--lowvram", "--highvram", "--normalvram", "--novram")):
        comfy_args.append("--lowvram")
    if not any(a in comfy_args for a in ("--cache-none", "--cache-classic", "--cache-lru", "--cache-ram")):
        comfy_args.append("--cache-none")
    if "--disable-pinned-memory" not in comfy_args:
        comfy_args.append("--disable-pinned-memory")

    port = _get_port(comfy_args)
    ngrok_started = start_ngrok_tunnel(port) if use_ngrok else False
    tunnel_proc = start_cloudflare_tunnel(port) if use_cf else None

    print("\n" + "=" * 68, flush=True)
    print(f"  Launching ComfyUI: main.py {' '.join(comfy_args)}", flush=True)
    print("=" * 68 + "\n", flush=True)

    main_py = BASE_DIR / "main.py"
    try:
        return subprocess.call([sys.executable, str(main_py), *comfy_args], cwd=str(BASE_DIR))
    finally:
        if ngrok_started:
            try:
                from pyngrok import ngrok
                ngrok.kill()
            except Exception:
                pass
        if tunnel_proc and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
            try:
                tunnel_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tunnel_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
