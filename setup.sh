#!/usr/bin/env bash
# ==============================================================================
# Setup script for Qwythos-9B-v2 Quantization on Google Colab T4 via uv & Python 3.14
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=============================================================================="
echo "COLAB MODEL QUANTIZER SETUP (uv + Python 3.14)"
echo "=============================================================================="

# 0. Configure Linux Swap on disk if supported by host container
if [ ! -f "/swapfile" ] && command -v swapon &>/dev/null; then
    (
        fallocate -l 16G /swapfile 2>/dev/null || dd if=/dev/zero of=/swapfile bs=1M count=16384 status=none 2>/dev/null || true
        chmod 600 /swapfile 2>/dev/null || true
        mkswap /swapfile 2>/dev/null || true
        swapon /swapfile 2>/dev/null || true
    ) 2>/dev/null || true
fi
sync
sh -c "echo 3 > /proc/sys/vm/drop_caches" 2>/dev/null || true

# 1. Ensure uv is installed
if ! command -v uv &>/dev/null && [ ! -f "$HOME/.local/bin/uv" ] && [ ! -f "$HOME/.cargo/bin/uv" ]; then
    echo "[*] Installing uv (fast Python package and version manager)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
else
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    echo "[+] uv detected: $(uv --version)"
fi

# 2. Force installation and use of uv's managed Python 3.14 (not Colab system python)
echo "[*] Installing uv-provided Python 3.14 runtime (isolated from host)..."
uv python install 3.14

# 3. Clean up stale or broken virtual environment if needed
if [ -d ".venv" ]; then
    if ! .venv/bin/python -c "import sys; assert sys.version_info[:2] == (3, 14)" 2>/dev/null; then
        echo "[*] Refreshing virtual environment to ensure Python 3.14..."
        rm -rf .venv
    fi
fi

# 4. Create virtual environment specifically pinned to Python 3.14
if [ ! -d ".venv" ]; then
    echo "[*] Creating virtual environment with Python 3.14..."
    unset UV_SYSTEM_PYTHON || true
    UV_SYSTEM_PYTHON=0 uv venv --python 3.14 .venv
fi

# 5. Synchronize dependencies from pyproject.toml
echo "[*] Syncing PyTorch, Transformers, and TorchAO dependencies with uv..."
uv sync --quiet

# 6. Verify active Python environment
ACTUAL_PY=$(uv run python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")
echo "[+] Active environment Python version: $ACTUAL_PY"
if [[ "$ACTUAL_PY" != 3.14* ]]; then
    echo "[-] Error: Expected Python 3.14, but active Python is $ACTUAL_PY"
    exit 1
fi

echo "=============================================================================="
echo "[+] Setup complete! Python 3.14 environment is ready for INT4 W4A16 quantization."
echo "=============================================================================="
