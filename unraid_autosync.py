#!/usr/bin/env python3
"""EasyColab Mac -> Unraid 全自动热同步守护脚本（Python 原生实现，彻底规避 macOS TCC 对 /bin/bash 访问 Documents 的限制）。"""
import hashlib
import io
import json
import os
import py_compile
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
UNRAID_HOST = os.environ.get("UNRAID_HOST", "root@192.168.8.198")
UNRAID_IP = UNRAID_HOST.split("@")[-1]
REMOTE_BASE = "/mnt/user/appdata/easycolab"
LOCK_DIR = Path("/tmp/easycolab_unraid_autosync.lock")
HASH_FILE = Path("/tmp/easycolab_unraid_autosync.last_hash")
LOG_FILE = Path("/tmp/easycolab_unraid_autosync.log")
CORE_FILES = ["colab_panel.py", "deploy_colab_model.py", "tg_bot.py"]
SSH_KEY = Path.home() / ".ssh" / "id_ed25519"
SSH_OPTS = [
    *(["-i", str(SSH_KEY), "-o", "IdentitiesOnly=yes"] if SSH_KEY.is_file() else []),
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=4",
    "-o", "StrictHostKeyChecking=accept-new",
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    try:
        if LOG_FILE.is_file() and LOG_FILE.stat().st_size > 204800:
            tail = LOG_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()[-300:]
            LOG_FILE.write_text("\n".join(tail) + "\n", encoding="utf-8")
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
    if sys.stdout.isatty():
        print(line, flush=True)


def compute_hash() -> str:
    h = hashlib.sha256()
    for rel in CORE_FILES + [".qwen_pose_library/manifest.json"]:
        p = BASE_DIR / rel
        if p.is_file():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def check_syntax() -> bool:
    for rel in CORE_FILES:
        p = BASE_DIR / rel
        try:
            py_compile.compile(str(p), doraise=True)
        except Exception as e:
            log(f"⚠️ Python 语法检查未通过 ({rel})，跳过本次同步: {e}")
            return False
    node_bin = None
    for cand in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            node_bin = cand
            break
    if node_bin:
        try:
            txt = (BASE_DIR / "colab_panel.py").read_text(encoding="utf-8")
            scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", txt, re.S)
            if scripts:
                js = max(scripts, key=len)
                with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
                    tf.write(js)
                    tf_path = tf.name
                try:
                    r = subprocess.run([node_bin, "--check", tf_path], capture_output=True, text=True, timeout=20)
                    if r.returncode != 0:
                        log(f"⚠️ 网页内嵌 JS 语法检查未通过，跳过本次同步: {(r.stderr or '')[:200]}")
                        return False
                finally:
                    try:
                        os.unlink(tf_path)
                    except Exception:
                        pass
        except Exception as e:
            log(f"⚠️ JS 检查异常（忽略继续）: {e}")
    return True


def is_unraid_busy() -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    busy = []
    try:
        st = json.loads(opener.open(f"http://{UNRAID_IP}:18080/api/status", timeout=3).read().decode())
        if (st.get("deploy_state") or {}).get("running"):
            busy.append("deploy")
    except Exception:
        pass
    try:
        vs = json.loads(opener.open(f"http://{UNRAID_IP}:18080/api/video_status", timeout=3).read().decode())
        if vs.get("running") or vs.get("upscaling") or vs.get("busy"):
            busy.append("video_or_image")
    except Exception:
        pass
    return ",".join(busy)


def stream_files_to_unraid() -> bool:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in CORE_FILES:
            p = BASE_DIR / rel
            if p.is_file():
                data = p.read_bytes()
                ti = tarfile.TarInfo(name=rel)
                ti.size = len(data)
                ti.mtime = int(p.stat().st_mtime)
                ti.mode = 0o644
                tf.addfile(ti, io.BytesIO(data))
    payload = buf.getvalue()
    cmd = ["ssh", *SSH_OPTS, UNRAID_HOST, f"tar -xzf - -C {REMOTE_BASE}/src && docker restart easycolab-studio >/dev/null"]
    r = subprocess.run(cmd, input=payload, capture_output=True, timeout=60)
    if r.returncode != 0:
        log(f"⚠️ 同步或重启失败: {(r.stderr or b'').decode('utf-8', errors='replace')[:240]}")
        return False
    return True


def main() -> int:
    force = "--force" in sys.argv
    now_flag = "--now" in sys.argv

    try:
        LOCK_DIR.mkdir()
    except FileExistsError:
        try:
            if time.time() - LOCK_DIR.stat().st_mtime > 180:
                LOCK_DIR.rmdir()
                LOCK_DIR.mkdir()
            else:
                return 0
        except Exception:
            return 0

    try:
        if not now_flag:
            time.sleep(3)

        cur_hash = compute_hash()
        if not force and HASH_FILE.is_file() and HASH_FILE.read_text(encoding="utf-8").strip() == cur_hash:
            return 0

        if not check_syntax():
            return 0

        chk = subprocess.run(["ssh", *SSH_OPTS, UNRAID_HOST, "true"], capture_output=True, timeout=8)
        if chk.returncode != 0:
            err_msg = (chk.stderr or b"").decode("utf-8", errors="replace").strip().splitlines()
            log(f"ℹ️ 未连上 Unraid ({UNRAID_HOST})，跳过本次自动同步: {' | '.join(err_msg[-2:])}")
            return 0

        for round_i in range(30):
            busy = is_unraid_busy()
            if not busy:
                break
            if round_i == 0:
                log(f"⏳ 检测到 Unraid 正在执行任务 ({busy})，等待空闲后再热同步...")
            if round_i == 29:
                log("ℹ️ 等待超过 5 分钟 Unraid 仍繁忙，推迟到下次触发")
                return 0
            time.sleep(10)

        log(f"🔄 检测到 Mac 代码变更，正在热同步至 Unraid ({UNRAID_IP})...")
        if not stream_files_to_unraid():
            return 1

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        ready = False
        for _ in range(18):
            try:
                raw = opener.open(f"http://{UNRAID_IP}:18080/api/tg_config", timeout=2).read().decode("utf-8", errors="replace")
                if '"ok"' in raw:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(1)

        if ready:
            HASH_FILE.write_text(cur_hash, encoding="utf-8")
            log("✅ 自动热同步完成！Unraid 控制台与 TG 机器人已秒级更新上线。")
            return 0
        log("⚠️ 容器已重启但 18 秒内未就绪，请检查 Unraid docker logs easycolab-studio")
        return 1
    finally:
        try:
            LOCK_DIR.rmdir()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
