# ============================================================
# RL Codes — Reinforcement Learning Algorithms Collection
# Multi-stage Dockerfile (CPU + GPU variants)
# ============================================================

# ─── Stage 1: Base ──────────────────────────────────────────
FROM python:3.11-slim AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies (CPU-only first, MuJoCo added later)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─── Stage 2: CPU (no MuJoCo) ──────────────────────────────
FROM base AS cpu

# Copy project files
COPY . .

# Verify installation
RUN python -c "from rl_core.factory import AgentFactory; print(f'✅ RL Codes loaded: {len(AgentFactory.available())} algorithms')"

CMD ["python", "train.py", "--help"]

# ─── Stage 3: GPU (with CUDA + MuJoCo) ─────────────────────
FROM base AS gpu

# Install MuJoCo system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libosmesa6-dev \
    libgl1-mesa-glx \
    libglfw3 \
    && rm -rf /var/lib/apt/lists/*

# Install MuJoCo
ENV MUJOCO_PY_MUJOCO_PATH=/root/.mujoco/mujoco210
RUN mkdir -p /root/.mujoco \
    && curl -o /root/.mujoco/mujoco210-linux-x86_64.tar.gz \
       https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz \
    && tar -xzf /root/.mujoco/mujoco210-linux-x86_64.tar.gz -C /root/.mujoco \
    && rm /root/.mujoco/mujoco210-linux-x86_64.tar.gz

ENV LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH}

# Install MuJoCo Python bindings
RUN pip install --no-cache-dir mujoco==2.3.7 gymnasium[mujoco]

# Copy project files
COPY . .

CMD ["python", "train.py", "--help"]
