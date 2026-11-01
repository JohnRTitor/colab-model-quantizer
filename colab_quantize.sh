#!/usr/bin/env bash
# ==============================================================================
# Google Colab Single-Cell Runner for Universal INT4 (W4A16) & INT8 (W8A16) Quantization
# (Runs on Colab T4 GPU using uv & Python 3.14)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=============================================================================="
echo "UNIVERSAL INT4 (W4A16) / INT8 (W8A16) QUANTIZATION RUNNER (COLAB T4 + UV + PYTHON 3.14)"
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

# 1. Inspect GPU hardware
if command -v nvidia-smi &>/dev/null; then
    echo "[+] NVIDIA GPU Detected:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "[!] Warning: No NVIDIA GPU detected. For fast quantization (~1 min), select T4 GPU:"
    echo "    In Google Colab, go to: Runtime > Change runtime type > T4 GPU."
fi

# 2. Run setup (installs uv, downloads Python 3.14, configures virtual environment)
SETUP_SCRIPT=""
for candidate in "$SCRIPT_DIR/setup.sh" "./setup.sh"; do
    if [ -f "$candidate" ]; then
        SETUP_SCRIPT="$candidate"
        break
    fi
done

if [ -n "$SETUP_SCRIPT" ]; then
    bash "$SETUP_SCRIPT"
fi

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# 3. Locate quantize.py
QUANT_SCRIPT=""
for candidate in "$SCRIPT_DIR/quantize.py" "./quantize.py"; do
    if [ -f "$candidate" ]; then
        QUANT_SCRIPT="$candidate"
        break
    fi
done

if [ -z "$QUANT_SCRIPT" ]; then
    echo "[-] Error: Could not locate quantize.py."
    exit 1
fi

# 4. Check for required arguments
if [ $# -lt 2 ]; then
    echo "=============================================================================="
    echo "Usage: bash colab_quantize.sh <input_model> <output_model> [--bits 4|8] [options]"
    echo ""
    echo "Arguments:"
    echo "  <input_model>   Hugging Face repo ID (e.g. 'empero-ai/Qwythos-9B-v2') or local path."
    echo "  <output_model>  Target Hugging Face repo (e.g. 'your-username/Qwythos-9B-v2-W4A16') or local directory."
    echo ""
    echo "Examples:"
    echo "  # Quantize to 4-bit (W4A16) and upload to Hugging Face Hub:"
    echo "  bash colab_quantize.sh empero-ai/Qwythos-9B-v2 your-username/Qwythos-9B-v2-W4A16 --bits 4"
    echo ""
    echo "  # Quantize to 8-bit (W8A16) and upload to Hugging Face Hub:"
    echo "  bash colab_quantize.sh empero-ai/Qwythos-9B-v2 your-username/Qwythos-9B-v2-W8A16 --bits 8"
    echo ""
    echo "  # Quantize any other model (e.g. Qwen2.5-7B, Llama-3.1):"
    echo "  bash colab_quantize.sh Qwen/Qwen2.5-7B-Instruct your-username/Qwen2.5-7B-W4A16 --bits 4"
    echo "=============================================================================="
    exit 1
fi

ARGS=("$@")

echo "[*] Launching quantization pipeline via uv under Python 3.14..."
echo "    Arguments: ${ARGS[*]}"
uv run --python 3.14 python "$QUANT_SCRIPT" "${ARGS[@]}"

echo "=============================================================================="
echo "[+] Pipeline complete! Quantized model is ready for Google Colab TPU v5e-1 / GPU."
echo "=============================================================================="
