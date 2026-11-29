FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai \
    EASYCOLAB_HOST=0.0.0.0 \
    EASYCOLAB_PROXY_HOST=0.0.0.0 \
    EASYCOLAB_OUTPUT_DIR=/data/outputs \
    EASYCOLAB_AUTOSTART_TG=0 \
    PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    XDG_DATA_HOME=/data/config/xdg_data \
    XDG_CONFIG_HOME=/data/config/xdg_config

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    rclone \
    curl \
    git \
    procps \
    psmisc \
    ca-certificates \
    tzdata \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip && pip install \
    google-colab-cli \
    keyrings.alt \
    pillow \
    numpy \
    requests \
    opencv-python-headless

WORKDIR /app

COPY colab_panel.py deploy_colab_model.py tg_bot.py docker_entrypoint.sh /app/
RUN chmod +x /app/docker_entrypoint.sh /app/tg_bot.py

EXPOSE 18080 30000

ENTRYPOINT ["/app/docker_entrypoint.sh"]
