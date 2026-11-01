# Colab Model Quantizer (INT4 W4A16 & INT8 W8A16)

A generic, production-grade quantization pipeline to quantize **any Safetensors model** (Qwythos, Qwen, Llama, Mistral, Gemma, Phi, etc.) into **TorchAO INT4 (W4A16)** or **INT8 (W8A16)** with **Zero-RAM Direct Safetensors Streaming** on **Google Colab T4 GPU** instances.

> **Tested and verified on Google Colab free tier** (Tesla T4 GPU with 15 GB VRAM and 12.7 GB Host RAM). Runs reliably with `< 100 MB` peak VRAM and `< 2.0 GB` peak Host RAM without requiring high-RAM runtimes or Colab Pro.

---

## ⚡ Key Highlights

- **Tested on Colab Free T4 GPU**: Validated end-to-end on free tier Colab (Tesla T4 GPU, 15 GB VRAM, 12.7 GB Host RAM) with zero CUDA or Host RAM OOM.
- **Required Explicit Parameters**: No assumptions—you specify exactly which model to quantize and where to save/publish it.
- **4-Bit (W4A16) & 8-Bit (W8A16)**:
  - `--bits 4`: Quantizes weights to INT4 with BF16 activations (~5.15 GB for 9B models), optimized to fit within 16 GB HBM on **Google Colab TPU v5e-1**.
  - `--bits 8`: Quantizes weights to INT8 with BF16 activations (~9.8 GB for 9B models) for near-lossless precision.
- **Direct Safetensors-to-Safetensors Streaming**: Memory-maps weights directly from disk with `safe_open`. Quantizes one tensor at a time on GPU and flushes directly into 2 GB shards.
  - **Peak VRAM**: `< 100 MB` (out of 14.56 GB on T4).
  - **Peak Host RAM**: `< 2.0 GB` (out of 12.67 GB on Colab).
  - **CUDA & Host OOMs**: **Mathematically eliminated**.
- **Upload First, Then Zip**: Pushes directly to Hugging Face Hub immediately upon quantization completion, then packages the files into a `.zip` archive for optional local download.
- **Single-File or Sharded**: By default outputs 2 GB shards + index. Use `--single-file` to output a single `model.safetensors` file.
- **Universal Multi-Model Support**: Automatically handles both single-file (`model.safetensors`) and multi-shard (`model.safetensors.index.json`) input checkpoints.
- **Architecture Preservation**: Vision encoders (`visual`, `vision_tower`, `merger`), embeddings (`embed_tokens`), and output heads (`lm_head`) remain in native precision (BF16) to ensure OCR and reasoning parity.
- **Isolated Python 3.14 via `uv`**: Uses Astral's standalone CPython 3.14, completely avoiding Google Colab's default Python 3.13 system environment.

---

## 📁 Repository Structure

```
colab-model-quantizer/
├── colab_quantize.sh          # Turnkey 1-command Colab T4 runner script
├── setup.sh                   # Environment setup (installs uv + Python 3.14)
├── quantize.py                # Universal streaming quantizer & Hub uploader
├── quantize_colab_t4.ipynb    # Interactive Colab Jupyter notebook
├── pyproject.toml             # uv project specification (Python >=3.14 + PyTorch/TorchAO)
├── .python-version            # Directs uv to CPython 3.14
├── .gitignore                 # Pre-configured gitignore
└── README.md                  # Complete documentation
```

---

## 🚀 Google Colab Quickstart

### 1. Select T4 GPU Runtime
In Google Colab:
> **Runtime** > **Change runtime type** > **Hardware accelerator** > **T4 GPU**

---

### 2. Run Quantization

#### Basic Syntax
```bash
!bash colab_quantize.sh <input_model> <output_model> [--bits 4|8] [options]
```

#### Examples

**Quantize Qwythos-9B-v2 to 4-bit (W4A16) and upload to Hugging Face Hub:**
```bash
!bash colab_quantize.sh empero-ai/Qwythos-9B-v2 your-username/Qwythos-9B-v2-W4A16 --bits 4
```

**Quantize Qwythos-9B-v2 to 8-bit (W8A16) and upload to Hugging Face Hub:**
```bash
!bash colab_quantize.sh empero-ai/Qwythos-9B-v2 your-username/Qwythos-9B-v2-W8A16 --bits 8
```

**Quantize Qwen2.5-7B-Instruct to 4-bit as a single file:**
```bash
!bash colab_quantize.sh Qwen/Qwen2.5-7B-Instruct your-username/Qwen2.5-7B-W4A16 --bits 4 --single-file
```

**Quantize locally without uploading to Hugging Face:**
```bash
!bash colab_quantize.sh empero-ai/Qwythos-9B-v2 ./checkpoints/my_quantized_model --bits 4
```

---

## 🛠️ CLI Flags Reference for `quantize.py`

```
positional arguments:
  model                 Input model source (Hugging Face repo ID or local path). Required.
  output                Output target (Hugging Face repo ID to upload, or local directory path). Required.

options:
  --bits {4,8}          Quantization precision in bits: 4 (W4A16) or 8 (W8A16). Default: 4
  --quant {w4a16,w8a16,int4,int8}
                        Quantization format alias (overrides --bits if set)
  --group-size GROUP_SIZE
                        Quantization group size (default: 128; use 0 for per-channel)
  --single-file         Save model into a single model.safetensors file instead of 2GB shards
  --no-zip              Skip packaging the checkpoint into a .zip archive after upload
  --hf-token HF_TOKEN   Hugging Face write token (or set HF_TOKEN env var / Colab Secrets)
  --private             Make uploaded Hugging Face repository private
  --preserve-modules [MODULES ...]
                        Additional module regex patterns to preserve unquantized
  --skip-vision-preservation
                        Quantize vision encoder weights as well (not recommended)
  --upload-only         Directly upload existing output directory to HF Hub without quantizing
```

---

## 🎯 Running on Google Colab TPU v5e-1

Once published to Hugging Face Hub (e.g. `your-username/Qwythos-9B-v2-W4A16`):

1. Switch Google Colab runtime:
   > **Runtime** > **Change runtime type** > **TPU v5e**
2. Run inference with PyTorch/XLA:
```python
import torch
import torch_xla.core.xla_model as xm
from transformers import AutoModelForImageTextToText, AutoTokenizer

device = xm.xla_device()
model_id = "your-username/Qwythos-9B-v2-W4A16"

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    trust_remote_code=True,
).to(device)

print("[+] Quantized model loaded successfully on TPU v5e!")
```
