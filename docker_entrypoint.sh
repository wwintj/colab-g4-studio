#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data/config/colab-cli /data/config/xdg_data /data/config/xdg_config /data/outputs /root/.config

# 将 colab-cli 配置目录持久化映射到 /data/config/colab-cli
rm -rf /root/.config/colab-cli
ln -s /data/config/colab-cli /root/.config/colab-cli

# 将全部核心状态与凭证文件持久化软链到 /data/config/
for fname in \
  .colab_accounts.json \
  .colab_endpoint.json \
  .gdrive_rclone.conf \
  .tg_bot_config.json \
  .tg_bot_status.json \
  .custom_hf_models.json \
  .colab_panel_logs.json; do
  rm -f "/app/${fname}"
  ln -s "/data/config/${fname}" "/app/${fname}"
done

# 若 Linux PlaintextKeyring 尚未写入 OAuth Token，自动从迁移过来的 token.json 或 .colab_accounts.json 免登录激活
python3 - <<'PY'
import json, os
from pathlib import Path
try:
    import keyring
    from colab_cli.auth import KEYRING_SERVICE_NAME, KEYRING_USERNAME
    existing = keyring.get_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME)
    if not existing:
        tok_raw = ""
        tok_file = Path("/data/config/colab-cli/token.json")
        if tok_file.is_file():
            tok_raw = tok_file.read_text(encoding="utf-8").strip()
        if not tok_raw:
            acc_file = Path("/data/config/.colab_accounts.json")
            if acc_file.is_file():
                accs = json.loads(acc_file.read_text(encoding="utf-8"))
                if isinstance(accs, dict):
                    # 优先选有付费余额或 g4_eligible 的主账号
                    ranked = sorted(
                        accs.values(),
                        key=lambda a: (bool(a.get("g4_eligible")), float(a.get("cu_balance") or 0.0)),
                        reverse=True,
                    )
                    for a in ranked:
                        if a.get("token_json"):
                            tok_raw = str(a["token_json"])
                            break
        if tok_raw:
            keyring.set_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME, tok_raw)
            print("[entrypoint] ✅ 已自动将 Colab OAuth 凭证注入 Linux Keyring（零重新登录）！", flush=True)
except Exception as e:
    print(f"[entrypoint] ℹ️ Keyring 初始化提示: {e}", flush=True)
PY

# 后台守护：永久固定 30000 代理网关 (OpenAI + Anthropic Claude Code)
(
  while true; do
    python3 -u /app/deploy_colab_model.py --proxy-daemon --proxy-port 30000 || true
    sleep 2
  done
) &

# 后台守护：24x7 Telegram 远程控制机器人 (直连本地 2GB telegram-bot-api)
(
  while true; do
    python3 -u /app/tg_bot.py || true
    sleep 3
  done
) &

# 主进程：EasyColab 可视化网页控制台 (0.0.0.0:18080)
exec python3 -u /app/colab_panel.py --no-browser
