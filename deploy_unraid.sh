#!/usr/bin/env bash
# EasyColab G4 Studio — 一键部署/升级至 Unraid 24×7 Docker (含 TG 2GB 机器人 + 免重登凭证迁移)
# 用法：bash deploy_unraid.sh
# 可选覆盖目标地址：UNRAID_HOST=root@192.168.8.198 bash deploy_unraid.sh
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
UNRAID_HOST="${UNRAID_HOST:-root@192.168.8.198}"
UNRAID_IP="${UNRAID_HOST#*@}"
REMOTE_BASE="/mnt/user/appdata/easycolab"
REMOTE_OUTPUT_DIR="${REMOTE_OUTPUT_DIR:-/mnt/user/homelab/rtx6000pro}"

echo "========================================================================"
echo " 🚀 EasyColab G4 Studio + Telegram 2GB 机器人 · 一键部署至 Unraid"
echo "    目标主机: ${UNRAID_HOST}  |  程序配置: ${REMOTE_BASE}"
echo "    成品保存: ${REMOTE_OUTPUT_DIR}"
echo "========================================================================"

TMP_TOK="$(mktemp /tmp/easycolab_tok.XXXXXX)"
chmod 600 "$TMP_TOK"
SSH_CTL="/tmp/easycolab_ssh_$$.sock"
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=${SSH_CTL}" -o ControlPersist=300)
RSYNC_RSH="ssh -o ControlMaster=auto -o ControlPath=${SSH_CTL} -o ControlPersist=300"

cleanup() {
  ssh -o "ControlPath=${SSH_CTL}" -O exit "$UNRAID_HOST" >/dev/null 2>&1 || true
  rm -f "$TMP_TOK" "$SSH_CTL"
}
trap cleanup EXIT

# 1. 从本机 Mac Keychain 导出当前活跃 Colab OAuth Token（仅临时用于迁移，结束自动销毁）
echo "🔑 [1/5] 正在读取本机已登录的 Colab 凭证..."
if [ -x "$DIR/.venv/bin/python" ]; then
  "$DIR/.venv/bin/python" - "$TMP_TOK" <<'PY' || true
import sys
from pathlib import Path
try:
    import keyring
    from colab_cli.auth import KEYRING_SERVICE_NAME, KEYRING_USERNAME
    tok = keyring.get_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME)
    if tok:
        Path(sys.argv[1]).write_text(tok, encoding="utf-8")
        print("   ✅ 已提取本机活跃 Colab OAuth Token（Unraid 端零重新登录）")
except Exception as e:
    print(f"   ℹ️ 跳过 Keychain 提取: {e}")
PY
fi

# 2. 建立复用 SSH 连接（整个部署只需输一次密码）并准备持久化目录
echo "📁 [2/5] 正在连接 Unraid 并初始化目录结构（只需输一次密码）..."
ssh "${SSH_OPTS[@]}" "$UNRAID_HOST" "mkdir -p ${REMOTE_BASE}/src ${REMOTE_BASE}/config/colab-cli ${REMOTE_BASE}/poses '${REMOTE_OUTPUT_DIR}'"

# 3. 同步核心程序代码与 Docker 配置（每次升级都会覆盖更新）
echo "📦 [3/5] 正在同步最新程序代码与 Dockerfile 至 Unraid..."
rsync -avz --progress -e "$RSYNC_RSH" \
  "$DIR/colab_panel.py" \
  "$DIR/deploy_colab_model.py" \
  "$DIR/tg_bot.py" \
  "$DIR/Dockerfile" \
  "$DIR/docker-compose.yml" \
  "$DIR/docker_entrypoint.sh" \
  "${UNRAID_HOST}:${REMOTE_BASE}/src/"

# 同步 170 套 3D 姿势库（仅 ~2.8MB）
if [ -d "$DIR/.qwen_pose_library" ]; then
  echo "🕺 正在同步 170 套 3D 姿势库至 Unraid..."
  rsync -az -e "$RSYNC_RSH" "$DIR/.qwen_pose_library/" "${UNRAID_HOST}:${REMOTE_BASE}/poses/"
fi

# 4. 迁移 Colab 多账户凭证与 20T 云盘 rclone 凭证（不覆盖 Unraid 已有 TG 配置；兼容 macOS openrsync）
echo "☁️ [4/5] 正在安全同步 Colab 账号与 20T Google Drive 凭证..."
for cf in .colab_accounts.json .gdrive_rclone.conf .custom_hf_models.json; do
  if [ -f "$DIR/$cf" ]; then
    rsync -az -e "$RSYNC_RSH" "$DIR/$cf" "${UNRAID_HOST}:${REMOTE_BASE}/config/$cf"
  fi
done
if [ -f "$DIR/.tg_bot_config.json" ]; then
  rsync -az --ignore-existing -e "$RSYNC_RSH" "$DIR/.tg_bot_config.json" "${UNRAID_HOST}:${REMOTE_BASE}/config/.tg_bot_config.json"
fi
if [ -s "$TMP_TOK" ]; then
  rsync -az --ignore-existing -e "$RSYNC_RSH" "$TMP_TOK" "${UNRAID_HOST}:${REMOTE_BASE}/config/colab-cli/token.json"
fi
if [ -f "$HOME/.config/colab-cli/settings.json" ]; then
  rsync -az -e "$RSYNC_RSH" "$HOME/.config/colab-cli/settings.json" "${UNRAID_HOST}:${REMOTE_BASE}/config/colab-cli/settings.json"
fi

# 5. 锁定凭证权限并在 Unraid 上构建启动 24x7 容器（自动兼容有无 docker compose 插件）
echo "🐳 [5/5] 正在 Unraid 上构建并启动 easycolab-studio 容器（首次构建约 1~2 分钟）..."
ssh "${SSH_OPTS[@]}" "$UNRAID_HOST" bash -s -- "$REMOTE_BASE" "$UNRAID_IP" "$REMOTE_OUTPUT_DIR" <<'REMOTE_EOF'
set -euo pipefail
REMOTE_BASE="$1"
UNRAID_IP="$2"
REMOTE_OUTPUT_DIR="$3"

chmod 600 \
  "${REMOTE_BASE}/config/.colab_accounts.json" \
  "${REMOTE_BASE}/config/.gdrive_rclone.conf" \
  "${REMOTE_BASE}/config/.tg_bot_config.json" \
  "${REMOTE_BASE}/config/colab-cli/token.json" 2>/dev/null || true

mkdir -p "${REMOTE_OUTPUT_DIR}"
chmod 777 "${REMOTE_OUTPUT_DIR}" 2>/dev/null || true
cd "${REMOTE_BASE}/src"
chmod +x docker_entrypoint.sh

if docker compose version >/dev/null 2>&1; then
  EASYCOLAB_TG_API_BASE="http://${UNRAID_IP}:8081" EASYCOLAB_HOST_OUTPUT_DIR="${REMOTE_OUTPUT_DIR}" docker compose up -d --build
elif command -v docker-compose >/dev/null 2>&1; then
  EASYCOLAB_TG_API_BASE="http://${UNRAID_IP}:8081" EASYCOLAB_HOST_OUTPUT_DIR="${REMOTE_OUTPUT_DIR}" docker-compose up -d --build
else
  echo "   ℹ️ Unraid 未安装 docker compose 插件，改用原生 docker build/run 启动..."
  docker build -t easycolab-studio:latest .
  docker rm -f easycolab-studio >/dev/null 2>&1 || true
  docker run -d \
    --name easycolab-studio \
    --restart unless-stopped \
    --network host \
    -e TZ=Asia/Shanghai \
    -e EASYCOLAB_HOST=0.0.0.0 \
    -e COLAB_PANEL_PORT=18080 \
    -e EASYCOLAB_PROXY_HOST=0.0.0.0 \
    -e EASYCOLAB_OUTPUT_DIR=/data/outputs \
    -e EASYCOLAB_OUTPUT_DISPLAY_DIR="${REMOTE_OUTPUT_DIR}" \
    -e EASYCOLAB_TG_API_BASE="http://${UNRAID_IP}:8081" \
    -e EASYCOLAB_AUTOSTART_TG=0 \
    -e PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    -e XDG_DATA_HOME=/data/config/xdg_data \
    -e XDG_CONFIG_HOME=/data/config/xdg_config \
    -v "${REMOTE_BASE}/src/colab_panel.py:/app/colab_panel.py:ro" \
    -v "${REMOTE_BASE}/src/deploy_colab_model.py:/app/deploy_colab_model.py:ro" \
    -v "${REMOTE_BASE}/src/tg_bot.py:/app/tg_bot.py:ro" \
    -v "${REMOTE_BASE}/config:/data/config" \
    -v "${REMOTE_OUTPUT_DIR}:/data/outputs" \
    -v "${REMOTE_BASE}/poses:/app/.qwen_pose_library" \
    -v "/mnt/user/appdata/telegram-bot-api:/var/lib/telegram-bot-api:ro" \
    easycolab-studio:latest
fi
REMOTE_EOF

echo ""
echo "⏳ 等待控制台就绪..."
READY=0
for _ in $(seq 1 30); do
  if curl -s --noproxy '*' --max-time 2 "http://${UNRAID_IP}:18080/api/tg_config" | grep -q '"ok"'; then
    READY=1
    break
  fi
  sleep 1.5
done

if [ "$READY" -ne 1 ]; then
  echo "⚠️ 控制台暂未响应，打印最近 20 行容器日志便于排查："
  ssh "${SSH_OPTS[@]}" "$UNRAID_HOST" "docker logs --tail 20 easycolab-studio" || true
  exit 1
fi

echo ""
echo "========================================================================"
echo " 🎉 EasyColab G4 Studio 已成功部署至 Unraid 24×7 运行！"
echo "    • 网页控制台 (Mac/iPad/手机):  http://${UNRAID_IP}:18080"
echo "    • 永久固定 AI 网关 (Claude/OAI): http://${UNRAID_IP}:30000"
echo "    • 生成成品保存目录 (Unraid SMB): ${REMOTE_OUTPUT_DIR}"
echo "    • 下一步：打开网页右上角「🤖 TG」填进 @BotFather Token 即可手机遥控！"
echo "========================================================================"
