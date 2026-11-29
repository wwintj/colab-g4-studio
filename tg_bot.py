#!/usr/bin/env python3
"""EasyColab G4 Studio — 24x7 Telegram 远程控制机器人 (原生支持 Local Bot API 2GB 无损直发)

特性：
- 原生对接本地 telegram-bot-api (如 http://192.168.8.198:8081)，支持流式上传最高 2 GB 原画视频与 4K 无损原图，亦兼容官方 api.telegram.org
- 零第三方重依赖（纯 Python 标准库 + 可选 ffprobe/ffmpeg 提取视频尺寸与封面缩略图）
- 严格白名单鉴权 (allowed_user_ids) + 网页端一键 120 秒安全绑定模式
- 配置热重载 (.tg_bot_config.json)，在网页控制台修改保存后无需重启容器即刻生效
- 全内联按钮菜单：查状态/算力、选模型+GPU一键开机/蹲守抢G4、一键关机、对话/看图反推、双引擎生图(H3 4K & Qwen-2.1 BF16)、3D控姿势、有声视频、2K超分与成品自动推送
"""

import base64
import http.client
import json
import mimetypes
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / ".tg_bot_config.json"
STATUS_FILE = BASE_DIR / ".tg_bot_status.json"
STATE_FILE = BASE_DIR / ".tg_bot_state.json"
ENDPOINT_FILE = BASE_DIR / ".colab_endpoint.json"
POSE_MANIFEST_FILE = BASE_DIR / ".qwen_pose_library" / "manifest.json"

os.environ["no_proxy"] = "127.0.0.1,localhost,0.0.0.0,::1"
os.environ["NO_PROXY"] = "127.0.0.1,localhost,0.0.0.0,::1"

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_SYS_OPENER = urllib.request.build_opener()

MODELS_CATALOG = [
    ("glm53", "⚡ GLM-5.3 321B (大脑/看图)", "MikeRoz/GLM-5.3-Flash-Uncensored-4.05bpw-h6-exl3", "GLM-5.3-Flash-4.05bpw", "*.safetensors", 131072),
    ("qwen38", "🧠 Qwen3.8 27B (大脑·快启)", "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF", "Huihui-Qwen3.8-27B-abliterated-GGUF", "Huihui-Qwen3.8-27B-abliterated-bf16.gguf", 262144),
    ("h3img", "📸 MiniMax-H3-Image (4K生图)", "Comfy-Org/MiniMax-H3-Image", "MiniMax-H3-Image", "*.safetensors", 262144),
    ("qwen21", "🎨 Qwen-Image-2.1 (BF16·3D控姿)", "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized", "Qwen-Image-2.1-Uncensored", "*.safetensors", 262144),
    ("h3vid", "🎬 MiniMax-H3 (有声视频)", "MiniMaxAI/MiniMax-H3", "MiniMax-H3", "FL2VA/*.safetensors", 262144),
    ("ref2va", "🕺 MiniMax-H3-Ref2VA (白模)", "MiniMaxAI/MiniMax-H3", "MiniMax-H3-Ref2VA", "Ref2VA/*.safetensors", 262144),
    ("longcat", "🎭 LongCat-Avatar (数字人)", "meituan-longcat/LongCat-Video-Avatar-1.6", "LongCat-Video-Avatar-1.6", "base_model/*.safetensors", 262144),
]
MODEL_BY_KEY = {m[0]: m for m in MODELS_CATALOG}

DEFAULT_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "bot_token": "",
    "api_base": "http://192.168.8.198:8081",
    "allowed_user_ids": [],
    "default_chat_id": 0,
    "panel_url": "http://127.0.0.1:18080",
    "push_finished_media": True,
    "push_deploy_alerts": True,
    "send_lossless_doc": False,
    "arm_bind_until": 0.0,
}

# 运行时内存态（按 chat_id 记录工作模式、最近参考图/提示词、已发送成品去重集合）
USER_MODES: Dict[int, str] = {}           # chat_id -> auto|chat|h3_image|qwen_image|qwen_pose|video
USER_LAST_PHOTO: Dict[int, str] = {}      # chat_id -> data:image/...;base64,...
USER_LAST_PROMPT: Dict[int, str] = {}     # chat_id -> last prompt
USER_LAST_FILE: Dict[int, str] = {}       # chat_id -> last generated filename
USER_QWEN_RECIPE: Dict[int, str] = {}     # chat_id -> author|turbo
SENT_MEDIA_FILES: set = set()
SENT_LOCK = threading.Lock()
ACTIVE_WATCH_THREADS: Dict[str, bool] = {}


def _log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] [TG-Bot] {msg}", flush=True)


def _is_lan_url(url: str) -> bool:
    try:
        h = (urllib.parse.urlparse(url).hostname or "").lower()
        return (
            h in ("localhost", "127.0.0.1", "0.0.0.0", "::1")
            or h.startswith(("192.168.", "10.", "172.16.", "172.17.", "172.18.", "172.19.", "172.2", "172.30.", "172.31."))
            or h.endswith(".local")
        )
    except Exception:
        return False


def load_config() -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_FILE.is_file():
        try:
            raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg.update(raw)
        except Exception:
            pass
    # 环境变量允许在 Docker 中提供默认 API 地址
    if not cfg.get("api_base"):
        cfg["api_base"] = os.environ.get("EASYCOLAB_TG_API_BASE", "http://192.168.8.198:8081")
    if not cfg.get("panel_url"):
        cfg["panel_url"] = os.environ.get("EASYCOLAB_PANEL_URL", "http://127.0.0.1:18080")
    cfg["allowed_user_ids"] = [int(x) for x in (cfg.get("allowed_user_ids") or []) if str(x).lstrip("-").isdigit()]
    return cfg


def save_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_config()
    cfg.update(updates)
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(CONFIG_FILE, 0o600)
    except Exception:
        pass
    return cfg


def write_status(data: Dict[str, Any]):
    try:
        cur = {}
        if STATUS_FILE.is_file():
            try:
                cur = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
            except Exception:
                cur = {}
        cur.update(data)
        cur["updated_at"] = time.time()
        STATUS_FILE.write_text(json.dumps(cur, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


def get_output_dir() -> Path:
    env_dir = os.environ.get("EASYCOLAB_OUTPUT_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    try:
        if ENDPOINT_FILE.is_file():
            ep = json.loads(ENDPOINT_FILE.read_text(encoding="utf-8"))
            raw = str(ep.get("local_save_dir") or "").strip()
            if raw:
                p = Path(os.path.expanduser(raw))
                if p.is_dir():
                    return p
    except Exception:
        pass
    p = Path.home() / "Movies" / "EasyColab"
    p.mkdir(parents=True, exist_ok=True)
    return p


class TgApiClient:
    """支持 Local Bot API (最高 2GB 流式上传) 与官方 Bot API 的轻量客户端"""

    def __init__(self, token: str, api_base: str):
        self.token = token.strip()
        self.api_base = (api_base or "http://192.168.8.198:8081").rstrip("/")
        self.is_lan = _is_lan_url(self.api_base)
        self.opener = _DIRECT_OPENER if self.is_lan else _SYS_OPENER

    def call(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 40.0) -> Dict[str, Any]:
        url = f"{self.api_base}/bot{self.token}/{method}"
        body = json.dumps(params or {}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as he:
            raw = he.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw)
            except Exception:
                return {"ok": False, "error_code": he.code, "description": raw[:300]}
        except Exception as e:
            return {"ok": False, "description": str(e)}

    def upload_file(
        self,
        method: str,
        fields: Dict[str, Any],
        files: Dict[str, Tuple[Path, str]],
        timeout: float = 600.0,
    ) -> Dict[str, Any]:
        """流式 multipart/form-data 上传，支持 2GB 单个大文件零爆内存上传至本地 telegram-bot-api"""
        parsed = urllib.parse.urlparse(f"{self.api_base}/bot{self.token}/{method}")
        boundary = f"----EasyColabTG{int(time.time() * 1000)}{random.randint(1000, 9999)}"
        crlf = b"\r\n"

        parts_meta: List[Tuple[str, Any]] = []
        total_len = 0

        for k, v in fields.items():
            if v is None:
                continue
            val_s = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else (
                "true" if v is True else ("false" if v is False else str(v))
            )
            chunk = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{val_s}\r\n"
            ).encode("utf-8")
            parts_meta.append(("bytes", chunk))
            total_len += len(chunk)

        for field_name, (fpath, fname) in files.items():
            ctype = mimetypes.guess_type(fname)[0] or "application/octet-stream"
            hdr = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{fname}"\r\n'
                f"Content-Type: {ctype}\r\n\r\n"
            ).encode("utf-8")
            fsize = fpath.stat().st_size
            parts_meta.append(("bytes", hdr))
            parts_meta.append(("file", fpath))
            parts_meta.append(("bytes", crlf))
            total_len += len(hdr) + fsize + len(crlf)

        tail = f"--{boundary}--\r\n".encode("utf-8")
        parts_meta.append(("bytes", tail))
        total_len += len(tail)

        # 若为非局域网且设置了外部代理，使用 urllib 回退；局域网本地 telegram-bot-api 直连流式上传
        if not self.is_lan and total_len < 52 * 1024 * 1024:
            buf = bytearray()
            for kind, obj in parts_meta:
                if kind == "bytes":
                    buf.extend(obj)
                else:
                    buf.extend(obj.read_bytes())
            req = urllib.request.Request(
                f"{self.api_base}/bot{self.token}/{method}",
                data=bytes(buf),
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            try:
                with self.opener.open(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as he:
                raw = he.read().decode("utf-8", errors="replace")
                try:
                    return json.loads(raw)
                except Exception:
                    return {"ok": False, "error_code": he.code, "description": raw[:300]}
            except Exception as e:
                return {"ok": False, "description": str(e)}

        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=timeout)
        try:
            conn.putrequest("POST", parsed.path)
            conn.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
            conn.putheader("Content-Length", str(total_len))
            conn.endheaders()
            for kind, obj in parts_meta:
                if kind == "bytes":
                    conn.send(obj)
                else:
                    with open(obj, "rb") as rf:
                        while True:
                            blk = rf.read(262144)
                            if not blk:
                                break
                            conn.send(blk)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw)
            except Exception:
                return {"ok": False, "error_code": resp.status, "description": raw[:300]}
        except Exception as e:
            return {"ok": False, "description": str(e)}
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def download_file_bytes(self, file_id: str) -> Tuple[Optional[bytes], str]:
        info = self.call("getFile", {"file_id": file_id}, timeout=25)
        if not info.get("ok"):
            return None, ""
        fpath = str((info.get("result") or {}).get("file_path") or "").strip()
        if not fpath:
            return None, ""
        # Local Bot API --local 模式可能直接返回容器内绝对路径 (如 /var/lib/telegram-bot-api/...)
        if fpath.startswith("/") and os.path.isfile(fpath):
            try:
                return Path(fpath).read_bytes(), os.path.basename(fpath)
            except Exception:
                pass
        rel_p = fpath.lstrip("/")
        if rel_p.startswith("var/lib/telegram-bot-api/"):
            rel_p = rel_p[len("var/lib/telegram-bot-api/"):]
            if rel_p.startswith(self.token + "/"):
                rel_p = rel_p[len(self.token) + 1:]
        dl_url = f"{self.api_base}/file/bot{self.token}/{urllib.parse.quote(rel_p, safe='/')}"
        try:
            with self.opener.open(urllib.request.Request(dl_url), timeout=60) as r:
                return r.read(), os.path.basename(rel_p)
        except Exception:
            return None, ""

    def send_text(self, chat_id: int, text: str, reply_markup: Optional[dict] = None, parse_mode: str = "") -> Dict[str, Any]:
        chunks = [text[i:i + 3900] for i in range(0, len(text), 3900)] or [""]
        last_res: Dict[str, Any] = {"ok": False}
        for idx, ch in enumerate(chunks):
            p: Dict[str, Any] = {"chat_id": chat_id, "text": ch}
            if parse_mode:
                p["parse_mode"] = parse_mode
            if reply_markup and idx == len(chunks) - 1:
                p["reply_markup"] = reply_markup
            last_res = self.call("sendMessage", p, timeout=25)
        return last_res

    def edit_text(self, chat_id: int, message_id: int, text: str, reply_markup: Optional[dict] = None) -> Dict[str, Any]:
        p: Dict[str, Any] = {"chat_id": chat_id, "message_id": message_id, "text": text[:4000]}
        if reply_markup is not None:
            p["reply_markup"] = reply_markup
        return self.call("editMessageText", p, timeout=20)

    def answer_callback(self, callback_query_id: str, text: str = ""):
        self.call("answerCallbackQuery", {"callback_query_id": callback_query_id, "text": text[:180]}, timeout=10)


def panel_api(panel_url: str, path: str, payload: Optional[dict] = None, timeout: float = 35.0) -> Dict[str, Any]:
    url = panel_url.rstrip("/") + path
    if payload is not None:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
    else:
        req = urllib.request.Request(url, method="GET")
    try:
        with _DIRECT_OPENER.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as he:
        raw = he.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except Exception:
            return {"ok": False, "error": f"HTTP {he.code}: {raw[:200]}"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _probe_video_meta(fpath: Path) -> Tuple[int, int, int, Optional[Path]]:
    w, h, dur = 0, 0, 0
    thumb_p: Optional[Path] = None
    if shutil.which("ffprobe"):
        try:
            out = subprocess.check_output(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height,duration:format=duration",
                    "-of", "json", str(fpath),
                ],
                text=True,
                timeout=12,
            )
            info = json.loads(out)
            streams = info.get("streams") or []
            if streams:
                w = int(streams[0].get("width") or 0)
                h = int(streams[0].get("height") or 0)
                d_s = streams[0].get("duration") or (info.get("format") or {}).get("duration") or 0
                dur = max(1, int(round(float(d_s)))) if d_s else 0
        except Exception:
            pass
    if shutil.which("ffmpeg"):
        try:
            tmp_th = Path(tempfile.gettempdir()) / f"ec_tg_thumb_{int(time.time()*1000)}.jpg"
            subprocess.run(
                ["ffmpeg", "-y", "-ss", "0.2", "-i", str(fpath), "-frames:v", "1", "-vf", "scale='min(320,iw)':-2", "-q:v", "4", str(tmp_th)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=12,
                check=False,
            )
            if tmp_th.is_file() and tmp_th.stat().st_size > 100:
                thumb_p = tmp_th
        except Exception:
            pass
    return w, h, dur, thumb_p


def send_media_file(
    api: TgApiClient,
    cfg: Dict[str, Any],
    chat_id: int,
    fpath: Path,
    caption: str = "",
    with_actions: bool = True,
) -> bool:
    if not fpath.is_file():
        return False
    fname = fpath.name
    low = fname.lower()
    sz_mb = fpath.stat().st_size / (1024 * 1024)
    is_img = low.endswith((".jpg", ".jpeg", ".png", ".webp"))
    is_vid = low.endswith((".mp4", ".mov", ".mkv", ".webm"))
    USER_LAST_FILE[chat_id] = fname

    markup = None
    if with_actions:
        if is_img:
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "🎲 再抽一张", "callback_data": "act:regen"},
                        {"text": "📥 无损原图", "callback_data": f"act:doc:{fname[:50]}"},
                    ],
                    [
                        {"text": "🕺 Qwen换3D姿势", "callback_data": f"act:pose_from:{fname[:46]}"},
                        {"text": "🎬 变H3有声视频", "callback_data": f"act:vid_from:{fname[:46]}"},
                    ],
                    [
                        {"text": "🎛️ 主菜单", "callback_data": "menu:main"},
                        {"text": "⏻ 一键关机", "callback_data": "act:stop_all"},
                    ],
                ]
            }
        elif is_vid:
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "🎲 再抽一条", "callback_data": "act:regen"},
                        {"text": "✨ ReCaVSR 2K超分", "callback_data": f"act:upscale:{fname[:48]}"},
                    ],
                    [
                        {"text": "🎛️ 主菜单", "callback_data": "menu:main"},
                        {"text": "⏻ 一键关机", "callback_data": "act:stop_all"},
                    ],
                ]
            }

    cap = (caption or f"📦 {fname} ({sz_mb:.1f} MB)")[:1000]
    with SENT_LOCK:
        SENT_MEDIA_FILES.add(fname)

    if is_img:
        # 4K 原图若 > 9.5MB，Telegram sendPhoto 有 10MB 压缩上限，自动改用 sendDocument 原画无损直发！
        if sz_mb > 9.5 or cfg.get("send_lossless_doc"):
            r_doc = api.upload_file("sendDocument", {"chat_id": chat_id, "caption": cap, "reply_markup": markup}, {"document": (fpath, fname)})
            if r_doc.get("ok"):
                return True
        r_ph = api.upload_file("sendPhoto", {"chat_id": chat_id, "caption": cap, "reply_markup": markup}, {"photo": (fpath, fname)})
        if r_ph.get("ok"):
            return True
        # 兜底用 sendDocument
        r_doc2 = api.upload_file("sendDocument", {"chat_id": chat_id, "caption": cap, "reply_markup": markup}, {"document": (fpath, fname)})
        return bool(r_doc2.get("ok"))

    if is_vid:
        w, h, dur, thumb_p = _probe_video_meta(fpath)
        try:
            fields: Dict[str, Any] = {
                "chat_id": chat_id,
                "caption": cap,
                "supports_streaming": True,
                "reply_markup": markup,
            }
            if w > 0 and h > 0:
                fields["width"] = w
                fields["height"] = h
            if dur > 0:
                fields["duration"] = dur
            files_map: Dict[str, Tuple[Path, str]] = {"video": (fpath, fname)}
            if thumb_p and thumb_p.is_file():
                files_map["thumbnail"] = (thumb_p, "thumb.jpg")
            r_v = api.upload_file("sendVideo", fields, files_map, timeout=600)
            if r_v.get("ok"):
                return True
            r_d = api.upload_file("sendDocument", {"chat_id": chat_id, "caption": cap, "reply_markup": markup}, {"document": (fpath, fname)}, timeout=600)
            return bool(r_d.get("ok"))
        finally:
            if thumb_p and thumb_p.is_file():
                try:
                    thumb_p.unlink()
                except Exception:
                    pass
    return False


def build_main_menu(chat_id: int, cfg: Dict[str, Any]) -> Tuple[str, dict]:
    cur_mode = USER_MODES.get(chat_id, "auto")
    mode_labels = {
        "auto": "🤖 自动跟随云端当前模型",
        "chat": "🧠 大脑对话 / 看图反推 (GLM-5.3 / Qwen3.8)",
        "h3_image": "📸 引擎A：MiniMax-H3-Image 4K 生图/换装",
        "qwen_image": "🎨 引擎B：Qwen-Image-2.1 满血BF16 生图/改图",
        "qwen_pose": "🕺 引擎B：Qwen-Image-2.1 3D人偶控姿势",
        "video": "🎬 MiniMax-H3 有声视频 (文生/首帧)",
    }
    push_on = bool(cfg.get("push_finished_media", True))
    q_rec = USER_QWEN_RECIPE.get(chat_id, "author")
    txt = (
        "🎛️ EasyColab G4 Studio · Telegram 中控台\n"
        f"• 当前交互模式：{mode_labels.get(cur_mode, cur_mode)}\n"
        f"• Qwen2.1 采样档位：{'⚡ 8步 Turbo 极速' if q_rec == 'turbo' else '🏆 50步 作者满血质感'}\n"
        f"• 成品自动推送：{'✅ 开启' if push_on else '⚪ 关闭'}  |  通道：{'🏠 本地 2GB' if _is_lan_url(cfg.get('api_base','')) else '🌐 官方 API'}\n\n"
        "💡 直接发送【文字】或【图片+文字】即可对话 / 出图 / 控姿势 / 生视频！"
    )
    kb = {
        "inline_keyboard": [
            [
                {"text": "📊 状态与算力", "callback_data": "act:status"},
                {"text": "🚀 开机 / 切模型", "callback_data": "menu:boot"},
                {"text": "⏻ 一键关机", "callback_data": "act:stop_all"},
            ],
            [
                {"text": "🧠 大脑对话", "callback_data": "mode:chat"},
                {"text": "📸 H3 4K生图", "callback_data": "mode:h3_image"},
                {"text": "🎨 Qwen2.1生图", "callback_data": "mode:qwen_image"},
            ],
            [
                {"text": "🕺 Qwen 3D控姿", "callback_data": "mode:qwen_pose"},
                {"text": "🎬 H3有声视频", "callback_data": "mode:video"},
                {"text": "🤖 自动模式", "callback_data": "mode:auto"},
            ],
            [
                {"text": f"⚡ Qwen档位: {'8步' if q_rec == 'turbo' else '50步'}", "callback_data": "act:toggle_qwen_recipe"},
                {"text": "🕒 最近成品(5)", "callback_data": "act:recent"},
                {"text": "🛑 停止任务", "callback_data": "act:stop_task"},
            ],
            [
                {"text": f"📤 成品自动推送: {'✅开' if push_on else '⚪关'}", "callback_data": "act:toggle_push"},
            ],
        ]
    }
    return txt, kb


def build_boot_model_menu() -> Tuple[str, dict]:
    rows = []
    for i in range(0, len(MODELS_CATALOG), 2):
        row = []
        for m in MODELS_CATALOG[i:i + 2]:
            row.append({"text": m[1], "callback_data": f"bootm:{m[0]}"})
        rows.append(row)
    rows.append([{"text": "⬅️ 返回主菜单", "callback_data": "menu:main"}])
    return "🚀 请选择要启动/切换的云端模型（已存 20T 云盘均自动 16 路极速拉取）：", {"inline_keyboard": rows}


def build_boot_gpu_menu(model_key: str) -> Tuple[str, dict]:
    m = MODEL_BY_KEY.get(model_key)
    lbl = m[1] if m else model_key
    kb = {
        "inline_keyboard": [
            [
                {"text": "🔥 G4 (96GB 满血主力)", "callback_data": f"bootg:{model_key}:G4:0"},
                {"text": "🔁 G4 蹲守抢卡 (推荐)", "callback_data": f"bootg:{model_key}:G4:1"},
            ],
            [
                {"text": "⚡ H100 (80GB)", "callback_data": f"bootg:{model_key}:H100:0"},
                {"text": "🚀 A100 (40/80GB)", "callback_data": f"bootg:{model_key}:A100:0"},
            ],
            [
                {"text": "⬅️ 重选模型", "callback_data": "menu:boot"},
                {"text": "🎛️ 主菜单", "callback_data": "menu:main"},
            ],
        ]
    }
    return f"🎮 已选模型：{lbl}\n请选择目标 Colab GPU（勾选「蹲守抢卡」会在 503 满池时后台温柔重试，抢到立刻发消息通知您）：", kb


def _load_pose_picks() -> List[Dict[str, str]]:
    if not POSE_MANIFEST_FILE.is_file():
        return []
    try:
        items = json.loads(POSE_MANIFEST_FILE.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            return []
        curated = [x for x in items if x.get("src_cat") == "精选55"]
        pool = curated if len(curated) >= 12 else items
        # 挑 12 个有代表性的常见姿势（站/坐/跪/蹲/躺/芭蕾等）
        wanted_kw = [
            ("kneeling side", "跪姿侧身"),
            ("kneeling leaning", "跪姿后仰"),
            ("seated on floor", "坐姿地面"),
            ("sitting", "自然坐姿"),
            ("squatting", "蹲姿"),
            ("crawling", "俯身撑地"),
            ("laying back", "仰躺舒展"),
            ("prone", "俯卧抬头"),
            ("leaning", "倚靠回眸"),
            ("standing", "经典站姿"),
            ("bent over", "前倾伸展"),
            ("jumping", "动感跃起"),
        ]
        picks = []
        used = set()
        for kw, cn in wanted_kw:
            for it in pool:
                if it["file"] in used:
                    continue
                if kw in str(it.get("name") or "").lower():
                    picks.append({"file": it["file"], "name": it["name"], "label": f"{cn} ({it['name'][:14]})"})
                    used.add(it["file"])
                    break
        for it in pool:
            if len(picks) >= 12:
                break
            if it["file"] not in used:
                picks.append({"file": it["file"], "name": it["name"], "label": f"{it.get('cat','姿势')} · {it['name'][:14]}"})
                used.add(it["file"])
        return picks[:12]
    except Exception:
        return []


def build_pose_picker_menu() -> Tuple[str, dict]:
    picks = _load_pose_picks()
    rows = []
    for i in range(0, len(picks), 2):
        row = []
        for idx in range(i, min(i + 2, len(picks))):
            row.append({"text": f"🕺 {picks[idx]['label']}", "callback_data": f"qpose:{idx}"})
        rows.append(row)
    rows.append([
        {"text": "🎲 随机精选姿势", "callback_data": "qpose:rand"},
        {"text": "🎛️ 主菜单", "callback_data": "menu:main"},
    ])
    return "🕺 已收到角色原图！请点选一个 3D 姿势（云端 GPU 自动转素白模防串脸，25步 VNCCS 出图）：", {"inline_keyboard": rows}


def format_status_text(panel_url: str) -> str:
    st = panel_api(panel_url, "/api/status?force=1", timeout=25)
    if not st or st.get("error"):
        return f"❌ 获取状态失败：{st.get('error', '面板无响应')}"
    sessions = st.get("sessions") or []
    cu = st.get("cu_info") or {}
    cfg_ep = st.get("endpoint_cfg") or {}
    dep = st.get("deploy_state") or {}
    gd = st.get("gdrive_info") or {}
    met = st.get("metrics") or {}

    bal = cu.get("paid_balance")
    rate = float(cu.get("burn_rate_hourly") or 0.0)
    bal_s = f"{float(bal):.2f} CU" if bal is not None else "未知"
    active_m = cfg_ep.get("model_folder") or cfg_ep.get("model_id") or "未指定"
    sess_line = (
        f"🟢 运行中：{', '.join(s.get('name','?') + '(' + s.get('hardware','GPU') + ')' for s in sessions)}"
        if sessions else "⚪ 已关机（0 活跃实例 · 0.00 CU/h）"
    )
    lines = [
        "📊 EasyColab G4 Studio 实时状态",
        f"• 实例状态：{sess_line}",
        f"• 当前模型：{active_m}",
        f"• 算力余额：{bal_s}（速率 {rate:.2f} CU/h）",
    ]
    if met and met.get("vram_total_mb"):
        v_used = float(met.get("vram_used_mb") or 0) / 1024.0
        v_tot = float(met.get("vram_total_mb") or 0) / 1024.0
        lines.append(f"• GPU 显存：{v_used:.1f} / {v_tot:.1f} GB")
    if gd and gd.get("total_gb"):
        used_g = float(gd.get("used_gb") or 0)
        tot_g = float(gd.get("total_gb") or 0)
        tot_s = f"{tot_g/1024:.0f}TB" if tot_g >= 1024 else f"{tot_g:.0f}GB"
        lines.append(f"• 20T 云盘：{used_g:.1f} GB / {tot_s}（已存 {len(gd.get('drive_folders') or [])} 个模型）")
    if dep.get("running"):
        lines.append("• 后台部署：⏳ 正在执行开机/抢卡任务中...")
    return "\n".join(lines)


def _track_deploy_and_notify(api: TgApiClient, cfg: Dict[str, Any], chat_id: int, msg_id: int, label: str, gpu: str, retry_forever: bool):
    panel_url = cfg["panel_url"]
    t0 = time.time()
    last_txt = ""
    while time.time() - t0 < 7200:
        time.sleep(5)
        st = panel_api(panel_url, "/api/status", timeout=12)
        dep = st.get("deploy_state") or {}
        logs_d = panel_api(panel_url, "/api/logs", timeout=10)
        raw_logs = logs_d.get("logs") or logs_d.get("lines") or []
        tail_lines = raw_logs[-6:] if isinstance(raw_logs, list) else str(raw_logs).splitlines()[-6:]
        tail_snippet = ""
        for ln in reversed(tail_lines):
            s = str(ln).strip()
            if s and not s.startswith(("╭", "│", "╰")):
                tail_snippet = s[:140]
                break
        elap = int(time.time() - t0)
        if dep.get("running"):
            cur_txt = (
                f"🚀 正在部署 {label} ({gpu}{'·蹲守抢卡' if retry_forever else ''})\n"
                f"⏱ 已耗时：{elap}s\n"
                f"📜 最新进度：{tail_snippet or '初始化中...'}"
            )
            if cur_txt != last_txt:
                last_txt = cur_txt
                api.edit_text(chat_id, msg_id, cur_txt, {"inline_keyboard": [[{"text": "🛑 停止部署/抢卡", "callback_data": "act:stop_deploy"}]]})
            continue
        rc = dep.get("exit_code")
        if rc == 0:
            _, kb = build_main_menu(chat_id, load_config())
            api.edit_text(chat_id, msg_id, f"✅ {label} ({gpu}) 已就绪并上线！（耗时 {elap}s）\n现在可以直接发文字/发图使用。", kb)
        else:
            api.edit_text(
                chat_id,
                msg_id,
                f"❌ {label} ({gpu}) 启动未成功 (exit={rc})\n最后日志：{tail_snippet or '请查看网页控制台日志'}",
                {"inline_keyboard": [[{"text": "🔁 改用蹲守抢G4重试", "callback_data": "menu:boot"}, {"text": "🎛️ 主菜单", "callback_data": "menu:main"}]]},
            )
        return


def _track_generation_and_send(api: TgApiClient, cfg: Dict[str, Any], chat_id: int, msg_id: int, title_tag: str):
    panel_url = cfg["panel_url"]
    t0 = time.time()
    last_txt = ""
    sent_set: set = set()
    while time.time() - t0 < 2400:
        time.sleep(3)
        st = panel_api(panel_url, "/api/video_status", timeout=15)
        if not isinstance(st, dict):
            continue
        running = bool(st.get("running"))
        pct = int(st.get("pct") or 0)
        msg = str(st.get("message") or "").strip()
        err = str(st.get("error") or "").strip()
        comp = list(st.get("completed_videos") or [])
        latest = str(st.get("latest_video") or "").strip()
        if latest and latest not in comp:
            comp.append(latest)

        if running:
            bars = int(round(max(0, min(100, pct)) / 10.0))
            bar_s = "█" * bars + "░" * (10 - bars)
            cur_txt = f"⏳ {title_tag}\n[{bar_s}] {pct}% ({int(time.time()-t0)}s)\n{msg[:180]}"
            if cur_txt != last_txt:
                last_txt = cur_txt
                api.edit_text(chat_id, msg_id, cur_txt, {"inline_keyboard": [[{"text": "🛑 停止生成", "callback_data": "act:stop_task"}]]})
            continue

        if err:
            api.edit_text(chat_id, msg_id, f"❌ {title_tag} 失败：\n{err[:300]}", {"inline_keyboard": [[{"text": "🎛️ 主菜单", "callback_data": "menu:main"}]]})
            return

        # 等待面板把成品拉回本地目录（最多等 25 秒）
        out_dir = get_output_dir()
        delivered = 0
        for fn in comp:
            safe_fn = os.path.basename(str(fn))
            if not safe_fn or safe_fn in sent_set:
                continue
            target_p = out_dir / safe_fn
            for _ in range(15):
                if target_p.is_file() and target_p.stat().st_size > 1024:
                    break
                time.sleep(1.5)
            if target_p.is_file() and target_p.stat().st_size > 1024:
                sent_set.add(safe_fn)
                dt = int(time.time() - t0)
                cap = f"✅ {title_tag} 完成（{dt}s）\n📄 {safe_fn}"
                if send_media_file(api, load_config(), chat_id, target_p, caption=cap, with_actions=True):
                    delivered += 1
        if delivered > 0:
            api.edit_text(chat_id, msg_id, f"✅ {title_tag} 已完成并发送 {delivered} 个原画成品！（总耗时 {int(time.time()-t0)}s）")
        else:
            api.edit_text(chat_id, msg_id, f"✅ {title_tag} 已结束：{msg or '请在最近成品中查看'}", {"inline_keyboard": [[{"text": "🕒 查看最近成品", "callback_data": "act:recent"}]]})
        return


def _resolve_effective_mode(chat_id: int, panel_url: str) -> str:
    m = USER_MODES.get(chat_id, "auto")
    if m != "auto":
        return m
    st = panel_api(panel_url, "/api/status", timeout=8)
    mf = str((st.get("endpoint_cfg") or {}).get("model_folder") or "").lower()
    if "qwen-image-2.1" in mf:
        return "qwen_image"
    if "minimax-h3-image" in mf:
        return "h3_image"
    if "minimax-h3" in mf or "longcat" in mf:
        return "video"
    return "chat"


def _dispatch_generation(
    api: TgApiClient,
    cfg: Dict[str, Any],
    chat_id: int,
    eff_mode: str,
    prompt: str,
    photo_b64: str = "",
    pose_file: str = "",
    pose_label: str = "",
):
    panel_url = cfg["panel_url"]
    if prompt:
        USER_LAST_PROMPT[chat_id] = prompt
    if photo_b64:
        USER_LAST_PHOTO[chat_id] = photo_b64

    if eff_mode == "chat":
        m_wait = api.send_text(chat_id, f"🧠 正在调用云端无审查大脑{'（看图反推）' if photo_b64 else ''}...")
        mid = ((m_wait.get("result") or {}).get("message_id")) or 0
        res = panel_api(
            panel_url,
            "/api/chat_test",
            {
                "prompt": prompt or "请详细反推这张图的构图、人物穿搭、姿势、光影与摄影提示词。",
                "structured_video": False,
                "image_data_url": photo_b64,
            },
            timeout=150,
        )
        if res.get("error"):
            err_t = f"❌ 对话请求失败：{res.get('error')}"
            if mid:
                api.edit_text(chat_id, mid, err_t)
            else:
                api.send_text(chat_id, err_t)
            return
        reply = str(res.get("reply") or "(空回复)").strip()
        tps = res.get("speed_tps") or 0
        toks = res.get("tokens") or 0
        footer = f"\n\n⚡ {tps} tok/s ({toks} tokens)" if toks else ""
        full_txt = reply + footer
        if mid and len(full_txt) <= 3900:
            api.edit_text(chat_id, mid, full_txt)
        else:
            if mid:
                api.edit_text(chat_id, mid, "✅ 回复已生成：")
            api.send_text(chat_id, full_txt)
        return

    payload: Dict[str, Any] = {"prompt": prompt, "randomize_seed": True, "seed": -1, "batch_count": 1}
    title_tag = ""
    if eff_mode == "h3_image":
        payload.update({
            "mode": "image",
            "resolution": "3552x4736",
            "steps": 6,
            "clean_matte": True,
            "ref_images_b64": [photo_b64] if photo_b64 else [],
        })
        title_tag = "MiniMax-H3-Image 4K 生图" + ("(锁脸改图)" if photo_b64 else "")
    elif eff_mode in ("qwen_image", "qwen_pose"):
        q_rec = USER_QWEN_RECIPE.get(chat_id, "author")
        is_pose = (eff_mode == "qwen_pose" or bool(pose_file))
        is_edit = (not is_pose and bool(photo_b64))
        sub_m = "pose" if is_pose else ("edit" if is_edit else "t2i")
        if is_pose:
            steps, cfg_v, samp, sched = 25, 1.0, "euler", "simple"
            l1, l2, res_s = "VNCCS_QI2_PoseStudioV1.1.safetensors", "", "auto"
        elif q_rec == "turbo":
            steps, cfg_v, samp, sched = 8, 1.0, "euler", "simple"
            l1 = "Qwen-Image-2.1-NSFW-Image-Edit.safetensors" if is_edit else ""
            l2, res_s = "chatrlabs-omni-turbo-8step-fp32.safetensors", ("auto" if is_edit else "1152x1728")
        else:
            steps, cfg_v, samp, sched = (30 if is_edit else 50), 2.5, "er_sde", "beta"
            l1 = "Qwen-Image-2.1-NSFW-Image-Edit.safetensors" if is_edit else "chatrlabs-omni-lora-v0.1-bf16.safetensors"
            l2, res_s = "", ("auto" if is_edit else "1152x1728")
        payload.update({
            "mode": "qwen_image",
            "image_engine": "qwen21",
            "qwen_sub_mode": sub_m,
            "qwen_base_model": "chatr",
            "qwen_lora_1": l1,
            "qwen_lora_1_strength": 1.0,
            "qwen_lora_2": l2,
            "qwen_lora_2_strength": 1.0,
            "sampler_name": samp,
            "scheduler": sched,
            "cfg": cfg_v,
            "steps": steps,
            "resolution": res_s,
            "qwen_char_b64": photo_b64,
            "qwen_pose_file": pose_file,
            "qwen_auto_clay_pose": True,
        })
        title_tag = f"Qwen-Image-2.1 BF16 ({'3D控姿·' + pose_label if is_pose else ('保脸改图' if is_edit else f'{steps}步文生图')})"
    else:
        payload.update({
            "mode": "fl2va" if photo_b64 else "t2va",
            "resolution": "832x480",
            "num_frames": 124,
            "steps": 30,
            "fps": 24,
            "auto_h3_six_section": True,
        })
        if photo_b64:
            payload["first_frame_b64"] = photo_b64
        title_tag = "MiniMax-H3 有声视频" + ("(首帧图生)" if photo_b64 else "(文生)")

    m_wait = api.send_text(chat_id, f"⏳ 正在提交：{title_tag}...")
    mid = ((m_wait.get("result") or {}).get("message_id")) or 0
    res = panel_api(panel_url, "/api/video_generate", payload, timeout=40)
    if not res.get("ok"):
        err_s = str(res.get("error") or "提交失败")
        if mid:
            api.edit_text(chat_id, mid, f"❌ {title_tag} 提交失败：\n{err_s}", {"inline_keyboard": [[{"text": "🚀 去开机/切模型", "callback_data": "menu:boot"}]]})
        return
    if res.get("auto_switching") and mid:
        api.edit_text(chat_id, mid, f"🔄 {res.get('message') or '正在自动切换云端引擎并开始生成...'}")
    threading.Thread(target=_track_generation_and_send, args=(api, cfg, chat_id, mid, title_tag), daemon=True).start()


def _load_b64_from_output_file(fname: str) -> str:
    p = get_output_dir() / os.path.basename(fname)
    if not p.is_file():
        return ""
    ext = p.suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else ("image/webp" if ext == "webp" else "image/jpeg")
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def handle_callback(api: TgApiClient, cfg: Dict[str, Any], cb: Dict[str, Any]):
    cb_id = str(cb.get("id") or "")
    data = str(cb.get("data") or "")
    msg = cb.get("message") or {}
    chat_id = int((msg.get("chat") or {}).get("id") or 0)
    msg_id = int(msg.get("message_id") or 0)
    panel_url = cfg["panel_url"]

    api.answer_callback(cb_id)
    if not chat_id:
        return

    if data == "menu:main":
        txt, kb = build_main_menu(chat_id, cfg)
        api.edit_text(chat_id, msg_id, txt, kb)
        return

    if data == "menu:boot":
        txt, kb = build_boot_model_menu()
        api.edit_text(chat_id, msg_id, txt, kb)
        return

    if data.startswith("bootm:"):
        mkey = data.split(":", 1)[1]
        txt, kb = build_boot_gpu_menu(mkey)
        api.edit_text(chat_id, msg_id, txt, kb)
        return

    if data.startswith("bootg:"):
        parts = data.split(":")
        if len(parts) >= 4:
            _, mkey, gpu, retry_flag = parts[0], parts[1], parts[2], parts[3]
            m = MODEL_BY_KEY.get(mkey)
            if not m:
                api.send_text(chat_id, "❌ 未知模型")
                return
            retry_b = retry_flag == "1"
            res = panel_api(
                panel_url,
                "/api/deploy",
                {
                    "repo": m[2],
                    "folder": m[3],
                    "pattern": m[4],
                    "ctx": m[5],
                    "gpu": gpu,
                    "download_only": False,
                    "retry_until_ready": retry_b,
                    "from_power_btn": True,
                    "force_gpu": True,
                    "force_interrupt_llm": True,
                },
                timeout=20,
            )
            if not res.get("ok"):
                api.edit_text(chat_id, msg_id, f"❌ 启动部署失败：{res.get('message') or res.get('error') or '未知错误'}", {"inline_keyboard": [[{"text": "🎛️ 主菜单", "callback_data": "menu:main"}]]})
                return
            api.edit_text(
                chat_id,
                msg_id,
                f"🚀 已启动部署：{m[1]} ({gpu}{' · 蹲守抢卡' if retry_b else ''})\n正在实时追踪进度，就绪后立刻通知您...",
                {"inline_keyboard": [[{"text": "🛑 停止部署/抢卡", "callback_data": "act:stop_deploy"}]]},
            )
            threading.Thread(target=_track_deploy_and_notify, args=(api, cfg, chat_id, msg_id, m[1], gpu, retry_b), daemon=True).start()
        return

    if data.startswith("mode:"):
        new_m = data.split(":", 1)[1]
        USER_MODES[chat_id] = new_m
        txt, kb = build_main_menu(chat_id, cfg)
        api.edit_text(chat_id, msg_id, txt, kb)
        return

    if data == "act:status":
        st_txt = format_status_text(panel_url)
        api.edit_text(
            chat_id,
            msg_id,
            st_txt,
            {"inline_keyboard": [[{"text": "🔄 刷新状态", "callback_data": "act:status"}, {"text": "⏻ 一键关机", "callback_data": "act:stop_all"}], [{"text": "🎛️ 返回主菜单", "callback_data": "menu:main"}]]},
        )
        return

    if data == "act:stop_all":
        res = panel_api(panel_url, "/api/stop", {"reason": "telegram_bot_stop_all", "force_interrupt_llm": True}, timeout=30)
        api.send_text(chat_id, str(res.get("message") or ("✅ 已执行释放实例指令" if res.get("ok") else f"❌ 关机失败: {res.get('error')}")))
        return

    if data == "act:stop_deploy":
        res = panel_api(panel_url, "/api/stop", {"reason": "telegram_bot_stop_deploy", "force_interrupt_llm": True}, timeout=20)
        api.send_text(chat_id, str(res.get("message") or "🛑 已发送停止开机/抢卡指令"))
        return

    if data == "act:stop_task":
        panel_api(panel_url, "/api/video_cancel", {}, timeout=15)
        panel_api(panel_url, "/api/video_upscale_cancel", {}, timeout=15)
        api.send_text(chat_id, "🛑 已向云端发送停止当前生成任务指令。")
        return

    if data == "act:toggle_push":
        cur_p = bool(cfg.get("push_finished_media", True))
        new_cfg = save_config({"push_finished_media": not cur_p})
        txt, kb = build_main_menu(chat_id, new_cfg)
        api.edit_text(chat_id, msg_id, txt, kb)
        return

    if data == "act:toggle_qwen_recipe":
        USER_QWEN_RECIPE[chat_id] = "turbo" if USER_QWEN_RECIPE.get(chat_id, "author") == "author" else "author"
        txt, kb = build_main_menu(chat_id, cfg)
        api.edit_text(chat_id, msg_id, txt, kb)
        return

    if data == "act:recent":
        out_dir = get_output_dir()
        files = sorted(
            [p for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".mp4") and not p.name.startswith(".")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:5]
        if not files:
            api.send_text(chat_id, "📂 本地输出目录暂无成品。")
            return
        api.send_text(chat_id, f"🕒 正在发送最近 {len(files)} 条成品...")
        for fp in reversed(files):
            send_media_file(api, cfg, chat_id, fp, caption=f"🕒 历史成品：{fp.name}", with_actions=True)
        return

    if data == "act:regen":
        eff = _resolve_effective_mode(chat_id, panel_url)
        if eff == "chat":
            eff = "qwen_image"
        p_txt = USER_LAST_PROMPT.get(chat_id, "")
        ph_b64 = USER_LAST_PHOTO.get(chat_id, "")
        threading.Thread(target=_dispatch_generation, args=(api, cfg, chat_id, eff, p_txt, ph_b64), daemon=True).start()
        return

    if data.startswith("act:doc:"):
        fn = data[len("act:doc:"):]
        fp = get_output_dir() / os.path.basename(fn)
        if fp.is_file():
            api.upload_file("sendDocument", {"chat_id": chat_id, "caption": f"📥 无损原文件：{fp.name} ({fp.stat().st_size/(1024*1024):.1f} MB)"}, {"document": (fp, fp.name)})
        else:
            api.send_text(chat_id, f"⚠️ 未找到文件：{fn}")
        return

    if data.startswith("act:pose_from:"):
        fn = data[len("act:pose_from:"):]
        b64 = _load_b64_from_output_file(fn)
        if not b64:
            api.send_text(chat_id, f"⚠️ 无法读取原图：{fn}")
            return
        USER_LAST_PHOTO[chat_id] = b64
        USER_MODES[chat_id] = "qwen_pose"
        txt, kb = build_pose_picker_menu()
        api.send_text(chat_id, txt, kb)
        return

    if data.startswith("act:vid_from:"):
        fn = data[len("act:vid_from:"):]
        b64 = _load_b64_from_output_file(fn)
        if not b64:
            api.send_text(chat_id, f"⚠️ 无法读取原图：{fn}")
            return
        USER_MODES[chat_id] = "video"
        p_txt = USER_LAST_PROMPT.get(chat_id) or "Smooth natural cinematic motion, gentle breathing and subtle camera push-in, photorealistic lighting."
        threading.Thread(target=_dispatch_generation, args=(api, cfg, chat_id, "video", p_txt, b64), daemon=True).start()
        return

    if data.startswith("act:upscale:"):
        fn = data[len("act:upscale:"):]
        res = panel_api(panel_url, "/api/video_upscale", {"filename": fn, "preset": "2k"}, timeout=25)
        if res.get("ok"):
            api.send_text(chat_id, f"✨ 已提交 ReCaVSR 2K 流式超分：{fn}\n完成后将通过 2GB 本地通道自动原画推送给您！")
        else:
            api.send_text(chat_id, f"❌ 启动超分失败：{res.get('error', '请确认实例在线')}")
        return

    if data.startswith("qpose:"):
        pick_k = data.split(":", 1)[1]
        picks = _load_pose_picks()
        if not picks:
            api.send_text(chat_id, "⚠️ 本地未找到 3D 姿势库。")
            return
        chosen = random.choice(picks) if pick_k == "rand" else picks[min(len(picks) - 1, max(0, int(pick_k)))]
        char_b64 = USER_LAST_PHOTO.get(chat_id, "")
        if not char_b64:
            api.send_text(chat_id, "⚠️ 请先发送一张角色原图，再选择 3D 姿势。")
            return
        p_txt = USER_LAST_PROMPT.get(chat_id, "")
        threading.Thread(
            target=_dispatch_generation,
            args=(api, cfg, chat_id, "qwen_pose", p_txt, char_b64, chosen["file"], chosen["label"]),
            daemon=True,
        ).start()
        return


def handle_message(api: TgApiClient, cfg: Dict[str, Any], msg: Dict[str, Any]):
    chat_id = int((msg.get("chat") or {}).get("id") or 0)
    user = msg.get("from") or {}
    user_id = int(user.get("id") or 0)
    if not chat_id or not user_id:
        return

    allowed = set(cfg.get("allowed_user_ids") or [])
    arm_until = float(cfg.get("arm_bind_until") or 0.0)

    # 一键安全绑定模式（用户在网页端点击「开启120秒自动绑定」后发任意消息即可锁死白名单）
    if user_id not in allowed:
        if arm_until > time.time():
            new_allowed = sorted(allowed | {user_id})
            cfg = save_config({
                "allowed_user_ids": new_allowed,
                "default_chat_id": chat_id,
                "arm_bind_until": 0.0,
            })
            uname = user.get("username") or user.get("first_name") or str(user_id)
            _log(f"🔐 安全绑定白名单成功：user_id={user_id} (@{uname}), chat_id={chat_id}")
            api.send_text(chat_id, f"🔐 安全绑定成功！已将您的 Telegram ID (`{user_id}`) 设为唯一授权白名单，其他陌生人消息将全部静默忽略。")
            txt, kb = build_main_menu(chat_id, cfg)
            api.send_text(chat_id, txt, kb)
            return
        # 严格静默丢弃未授权用户，零泄露
        return

    if not cfg.get("default_chat_id"):
        cfg = save_config({"default_chat_id": chat_id})

    text = str(msg.get("text") or msg.get("caption") or "").strip()
    photos = msg.get("photo") or []
    doc = msg.get("document") or {}

    if text.startswith(("/start", "/menu", "菜单")):
        txt, kb = build_main_menu(chat_id, cfg)
        api.send_text(chat_id, txt, kb)
        return
    if text.startswith("/status"):
        api.send_text(chat_id, format_status_text(cfg["panel_url"]))
        return
    if text.startswith("/stop"):
        res = panel_api(cfg["panel_url"], "/api/stop", {"reason": "telegram_slash_stop", "force_interrupt_llm": True}, timeout=30)
        api.send_text(chat_id, str(res.get("message") or "✅ 已发送关机释放指令"))
        return

    photo_b64 = ""
    if photos:
        best_fid = str(photos[-1].get("file_id") or "")
        raw_b, fn = api.download_file_bytes(best_fid)
        if raw_b:
            photo_b64 = "data:image/jpeg;base64," + base64.b64encode(raw_b).decode("ascii")
    elif doc and str(doc.get("mime_type") or "").startswith("image/"):
        raw_b, fn = api.download_file_bytes(str(doc.get("file_id") or ""))
        if raw_b:
            mime = str(doc.get("mime_type") or "image/jpeg")
            photo_b64 = f"data:{mime};base64," + base64.b64encode(raw_b).decode("ascii")

    eff_mode = _resolve_effective_mode(chat_id, cfg["panel_url"])
    if photo_b64:
        USER_LAST_PHOTO[chat_id] = photo_b64
        if text:
            USER_LAST_PROMPT[chat_id] = text
        if eff_mode == "qwen_pose":
            txt, kb = build_pose_picker_menu()
            api.send_text(chat_id, txt, kb)
            return
        if not text and eff_mode in ("h3_image", "qwen_image"):
            # 用户只发了图没配字：弹出快捷选择（3D换姿势 / 变视频 / 看图反推）
            kb = {
                "inline_keyboard": [
                    [{"text": "🕺 用 Qwen2.1 换 3D 姿势", "callback_data": "mode:qwen_pose_pick"}, {"text": "🎬 拿这张图生 H3 视频", "callback_data": "act:vid_last_photo"}],
                    [{"text": "🧠 让 GLM-5.3 看图反推词", "callback_data": "act:vision_last_photo"}, {"text": "🎛️ 主菜单", "callback_data": "menu:main"}],
                ]
            }
            api.send_text(chat_id, "🖼️ 已收到您的图片！请点下方快捷动作，或者直接回复文字说明改图/换装要求：", kb)
            return

    if not text and not photo_b64:
        return

    threading.Thread(target=_dispatch_generation, args=(api, cfg, chat_id, eff_mode, text, photo_b64), daemon=True).start()


def _proactive_watcher_loop():
    """后台守护：监听新生成的成品（含网页端触发的任务）和抢卡/关机状态，主动推送至 TG"""
    out_dir = get_output_dir()
    known_files = {p.name for p in out_dir.iterdir() if p.is_file()} if out_dir.is_dir() else set()
    last_sess_online: Optional[bool] = None
    last_deploy_running: Optional[bool] = None

    while True:
        time.sleep(5)
        cfg = load_config()
        if not cfg.get("enabled") or not cfg.get("bot_token") or not cfg.get("default_chat_id"):
            continue
        chat_id = int(cfg["default_chat_id"])
        api = TgApiClient(cfg["bot_token"], cfg["api_base"])

        # 1. 监听新落盘的成品文件（如浏览器里发起的 4K 生图 / 视频 / 2K 超分）
        if cfg.get("push_finished_media", True):
            cur_out = get_output_dir()
            if cur_out.is_dir():
                for p in sorted(cur_out.iterdir(), key=lambda x: x.stat().st_mtime):
                    if not p.is_file():
                        continue
                    fn = p.name
                    if fn in known_files or fn.startswith(".") or fn.endswith((".part", ".tmp", ".json")):
                        continue
                    if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".mp4"):
                        known_files.add(fn)
                        continue
                    # 等待文件写完稳定（>= 2.5s 未修改且 > 2KB）
                    try:
                        st_f = p.stat()
                        if st_f.st_size < 2048 or (time.time() - st_f.st_mtime) < 2.5:
                            continue
                    except Exception:
                        continue
                    known_files.add(fn)
                    with SENT_LOCK:
                        already = fn in SENT_MEDIA_FILES
                    if not already:
                        _log(f"📤 检测到新成品落盘，自动推送至 TG: {fn}")
                        send_media_file(api, cfg, chat_id, p, caption=f"✨ 新成品已生成并同步（{p.stat().st_size/(1024*1024):.1f} MB）\n📄 {fn}", with_actions=True)

        # 2. 监听实例上线/下线/部署完成通知
        if cfg.get("push_deploy_alerts", True):
            st = panel_api(cfg["panel_url"], "/api/status", timeout=10)
            if isinstance(st, dict) and "sessions" in st:
                is_on = bool(st.get("sessions"))
                dep_run = bool((st.get("deploy_state") or {}).get("running"))
                dep_rc = (st.get("deploy_state") or {}).get("exit_code")
                active_m = (st.get("endpoint_cfg") or {}).get("model_folder") or ""
                if last_sess_online is True and not is_on:
                    cu_b = (st.get("cu_info") or {}).get("paid_balance")
                    bal_s = f"，剩余 {float(cu_b):.2f} CU" if cu_b is not None else ""
                    api.send_text(chat_id, f"💤 Colab GPU 实例已释放下线（扣费已归零 0.00 CU/h{bal_s}）。")
                if last_deploy_running is True and not dep_run and dep_rc == 0:
                    api.send_text(chat_id, f"🎉 部署/抢卡完成！云端模型【{active_m or 'GPU 实例'}】已在线就绪，可直接在 TG 或网页控制台使用！")
                last_sess_online = is_on
                last_deploy_running = dep_run


def main():
    _log("🚀 EasyColab Telegram 机器人守护进程已启动（支持配置热重载 + 2GB 本地 Bot API）")
    threading.Thread(target=_proactive_watcher_loop, daemon=True).start()

    offset = 0
    active_token = ""
    active_base = ""
    bot_username = ""

    while True:
        cfg = load_config()
        token = str(cfg.get("bot_token") or "").strip()
        api_base = str(cfg.get("api_base") or "http://192.168.8.198:8081").strip().rstrip("/")
        enabled = bool(cfg.get("enabled"))

        if not enabled or not token:
            write_status({"running": False, "online": False, "enabled": enabled, "bot_username": "", "api_base": api_base, "last_error": "未启用或未填写 Bot Token"})
            active_token = ""
            time.sleep(3)
            continue

        api = TgApiClient(token, api_base)
        if token != active_token or api_base != active_base:
            me = api.call("getMe", timeout=15)
            if not me.get("ok"):
                err_d = str(me.get("description") or "无法连接 Telegram API")
                _log(f"⚠️ 连接失败 ({api_base}): {err_d}")
                write_status({"running": True, "online": False, "enabled": True, "bot_username": "", "api_base": api_base, "last_error": err_d})
                time.sleep(6)
                continue
            bot_username = str((me.get("result") or {}).get("username") or "")
            active_token = token
            active_base = api_base
            _log(f"✅ 已上线：@{bot_username} -> {api_base} ({'本地2GB直连' if api.is_lan else '官方API'})")
            write_status({"running": True, "online": True, "enabled": True, "bot_username": bot_username, "api_base": api_base, "last_error": ""})

        res = api.call("getUpdates", {"offset": offset, "timeout": 25, "allowed_updates": ["message", "callback_query"]}, timeout=35)
        if not res.get("ok"):
            err_d = str(res.get("description") or "getUpdates 异常")
            write_status({"running": True, "online": False, "enabled": True, "bot_username": bot_username, "api_base": api_base, "last_error": err_d})
            time.sleep(4)
            continue

        write_status({"running": True, "online": True, "enabled": True, "bot_username": bot_username, "api_base": api_base, "last_error": ""})
        for upd in res.get("result") or []:
            uid = int(upd.get("update_id") or 0)
            if uid >= offset:
                offset = uid + 1
            try:
                if "callback_query" in upd:
                    cb = upd["callback_query"]
                    # 补充处理快捷发图后的三个内联按钮
                    cb_data = str(cb.get("data") or "")
                    cb_chat = int(((cb.get("message") or {}).get("chat") or {}).get("id") or 0)
                    cb_user = int((cb.get("from") or {}).get("id") or 0)
                    if cb_user not in set(cfg.get("allowed_user_ids") or []):
                        continue
                    if cb_data == "mode:qwen_pose_pick":
                        api.answer_callback(str(cb.get("id") or ""))
                        USER_MODES[cb_chat] = "qwen_pose"
                        t_p, k_p = build_pose_picker_menu()
                        api.send_text(cb_chat, t_p, k_p)
                    elif cb_data == "act:vid_last_photo":
                        api.answer_callback(str(cb.get("id") or ""))
                        ph = USER_LAST_PHOTO.get(cb_chat, "")
                        if ph:
                            threading.Thread(target=_dispatch_generation, args=(api, cfg, cb_chat, "video", "Smooth natural cinematic motion, gentle breathing and realistic lighting.", ph), daemon=True).start()
                    elif cb_data == "act:vision_last_photo":
                        api.answer_callback(str(cb.get("id") or ""))
                        ph = USER_LAST_PHOTO.get(cb_chat, "")
                        if ph:
                            threading.Thread(target=_dispatch_generation, args=(api, cfg, cb_chat, "chat", "请详细反推这张图的构图、人物特征、穿搭、姿势与摄影提示词。", ph), daemon=True).start()
                    else:
                        threading.Thread(target=handle_callback, args=(api, cfg, cb), daemon=True).start()
                elif "message" in upd:
                    handle_message(api, cfg, upd["message"])
            except Exception as e_u:
                _log(f"⚠️ 处理消息异常: {e_u}")


if __name__ == "__main__":
    main()
