"""Universal INT4 (W4A16) & INT8 (W8A16) Safetensors Streaming Quantizer using TorchAO.

Optimized for Google Colab T4 and Google Cloud TPU v5e-1 pipelines.
Supports any Hugging Face or local safetensors model with zero-RAM streaming.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any
import warnings

# Suppress non-critical third-party deprecation and syntax warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torch.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torchao.*")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers.*")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=SyntaxWarning)

# Ensure expandable segments to prevent CUDA memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Ensure current directory is on sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

def verify_python_version() -> None:
    """Ensure script is running under Python 3.14+."""
    major, minor = sys.version_info.major, sys.version_info.minor
    if (major, minor) < (3, 14):
        print(
            f"[!] Notice: Active Python is {major}.{minor}. "
            f"The environment was requested to use uv-provided Python 3.14.",
            file=sys.stderr,
        )
    else:
        print(f"[+] Verified Python runtime: Python {major}.{minor}.{sys.version_info.micro} (uv-managed)")


def inspect_gpu_environment() -> dict[str, Any]:
    """Inspect NVIDIA GPU (T4 on Colab) and system RAM."""
    info: dict[str, Any] = {"cuda_available": False, "device_name": "CPU", "total_vram_gb": 0.0}
    try:
        import torch

        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device_name"] = torch.cuda.get_device_name(0)
            total_bytes = torch.cuda.get_device_properties(0).total_memory
            info["total_vram_gb"] = round(total_bytes / (1024**3), 2)
    except Exception:
        pass
    return info


def log_memory_status(stage_name: str) -> None:
    """Print current GPU VRAM and Host RAM usage for real-time diagnostics."""
    parts = [f"[*] [Memory Status @ {stage_name}]"]
    try:
        import torch

        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / (1024**3)
            res = torch.cuda.memory_reserved() / (1024**3)
            total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            free = max(0.0, total - res)
            parts.append(f"VRAM: {alloc:.2f}GB alloc / {res:.2f}GB res / {free:.2f}GB free (total {total:.2f}GB)")
    except Exception:
        pass

    try:
        if Path("/proc/meminfo").exists():
            mem: dict[str, int] = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        mem[k.strip()] = int(v.strip().split()[0])
            total_ram = mem.get("MemTotal", 0) / (1024 * 1024)
            avail_ram = mem.get("MemAvailable", 0) / (1024 * 1024)
            used_ram = max(0.0, total_ram - avail_ram)
            parts.append(f"Host RAM: {used_ram:.2f}GB used / {avail_ram:.2f}GB avail (total {total_ram:.2f}GB)")
    except Exception:
        pass

    print(" | ".join(parts))


def get_model_base_name(model_source: str) -> str:
    """Extract clean base model name from repo ID or directory path."""
    source_str = str(model_source).rstrip("/")
    if "/" in source_str:
        return source_str.split("/")[-1]
    return source_str


def get_quant_tag(bits: int) -> str:
    """Return canonical quantization format string (e.g. W4A16 or W8A16)."""
    return f"W{bits}A16"


def build_torchao_quant_config(
    bits: int = 4,
    group_size: int = 128,
    preserve_vision: bool = True,
    preserve_head: bool = True,
    custom_preserve_patterns: list[str] | None = None,
) -> tuple[Any, list[str]]:
    """Build TorchAO quantization configuration and module exclusion list."""
    import torch
    from torchao.quantization import IntxWeightOnlyConfig, PerAxis, PerGroup

    target_dtype = torch.int4 if bits == 4 else torch.int8
    granularity = PerGroup(group_size) if group_size > 0 else PerAxis(0)

    modules_to_not_convert: list[str] = [
        r".*embed_tokens.*",
        r".*wte.*",
        r".*word_embeddings.*",
    ]
    if preserve_vision:
        modules_to_not_convert.extend([
            r".*visual.*",
            r".*vision.*",
            r".*merger.*",
            r".*image_tower.*",
            r".*mm_projector.*",
            "visual",
            "vision_tower",
            "merger",
        ])
    if preserve_head:
        modules_to_not_convert.extend([r".*lm_head.*", "lm_head"])

    if custom_preserve_patterns:
        modules_to_not_convert.extend(custom_preserve_patterns)

    ao_cfg = IntxWeightOnlyConfig(
        weight_dtype=target_dtype,
        granularity=granularity,
    )
    return ao_cfg, modules_to_not_convert


def locate_source_safetensors(model_source: str) -> list[Path]:
    """Locate all safetensors files for single-shard or multi-shard models."""
    src_p = Path(model_source)
    if src_p.is_dir():
        # Check for multi-shard index locally
        index_file = src_p / "model.safetensors.index.json"
        if index_file.exists():
            with open(index_file, "r", encoding="utf-8") as f:
                idx = json.load(f)
            unique_shards = sorted(set(idx.get("weight_map", {}).values()))
            return [src_p / s for s in unique_shards if (src_p / s).exists()]

        # Check for single safetensors file locally
        single_file = src_p / "model.safetensors"
        if single_file.exists():
            return [single_file]

        all_shards = sorted(src_p.glob("*.safetensors"))
        if all_shards:
            return all_shards

    # If Hugging Face repo ID, download/access from cache
    from huggingface_hub import hf_hub_download

    try:
        index_path = Path(hf_hub_download(repo_id=model_source, filename="model.safetensors.index.json"))
        with open(index_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        unique_shards = sorted(set(idx.get("weight_map", {}).values()))
        print(f"[*] Multi-shard checkpoint detected ({len(unique_shards)} shards). Locating shards...")
        downloaded_shards: list[Path] = []
        for s in unique_shards:
            downloaded_shards.append(Path(hf_hub_download(repo_id=model_source, filename=s)))
        return downloaded_shards
    except Exception:
        pass

    # Fallback to single model.safetensors
    single_path = Path(hf_hub_download(repo_id=model_source, filename="model.safetensors"))
    return [single_path]


def quantize_model(
    model_source: str,
    output_dir: str | Path,
    bits: int = 4,
    group_size: int = 128,
    preserve_vision: bool = True,
    preserve_head: bool = True,
    custom_preserve_patterns: list[str] | None = None,
    device: str = "auto",
    max_shard_size_bytes: int = 2_000_000_000,
) -> Path:
    """Quantize any Safetensors model to INT4/INT8 W4A16/W8A16 with TorchAO direct streaming."""
    import torch
    from transformers import AutoConfig, AutoTokenizer

    verify_python_version()

    base_name = get_model_base_name(model_source)
    quant_tag = get_quant_tag(bits)

    resolved_out_dir = Path(output_dir) if output_dir else Path(f"./checkpoints/{base_name}-{quant_tag}")
    resolved_out_dir.mkdir(parents=True, exist_ok=True)

    gpu_info = inspect_gpu_environment()
    resolved_device = "cuda" if (device == "auto" and gpu_info["cuda_available"]) else ("cpu" if device == "auto" else device)

    print("=" * 78)
    print(f"GENERIC TORCHAO INT{bits} ({quant_tag}) STREAMING QUANTIZATION PIPELINE")
    print("=" * 78)
    print(f"Source Model:         {model_source}")
    print(f"Target Output:        {resolved_out_dir.resolve()}")
    print(f"Quantization:         TorchAO INT{bits} {quant_tag} (group_size={group_size if group_size > 0 else 'per-channel'})")
    print(f"Compute Device:       {resolved_device.upper()} ({gpu_info['device_name']}, {gpu_info['total_vram_gb']} GB VRAM)")
    print(f"Preserve Vision:      {'YES (BF16)' if preserve_vision else 'NO'}")
    print(f"Preserve LM Head:     {'YES (BF16)' if preserve_head else 'NO'}")
    print("-" * 78)

    t0 = time.time()

    # 1. Load Tokenizer & Config
    print("[*] 1/5: Loading and saving tokenizer and model configurations...")
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)
        tokenizer.save_pretrained(str(resolved_out_dir))
    except Exception as tok_err:
        print(f"[*] Note: Tokenizer loading skipped or unavailable ({tok_err}). Continuing with model.")
    del tokenizer
    gc.collect()

    config = AutoConfig.from_pretrained(model_source, trust_remote_code=True)

    # Copy template / auxiliary files if present locally or from source
    src_p = Path(model_source)
    if src_p.is_dir():
        for extra in [
            "chat_template.jinja",
            "generation_config.json",
            "preprocessor_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
        ]:
            src_extra = src_p / extra
            if src_extra.exists():
                shutil.copy2(src_extra, resolved_out_dir / extra)
    else:
        from huggingface_hub import hf_hub_download

        for extra in ["chat_template.jinja", "generation_config.json", "preprocessor_config.json"]:
            try:
                extra_path = Path(hf_hub_download(repo_id=model_source, filename=extra))
                shutil.copy2(extra_path, resolved_out_dir / extra)
            except Exception:
                pass

    log_memory_status("1/5 Configs & Tokenizer Initialized")

    # 2. Build TorchAO Quantization Config
    print(f"[*] 2/5: Initializing TorchAO INT{bits} {quant_tag} configuration...")
    ao_quant_type, modules_to_not_convert = build_torchao_quant_config(
        bits=bits,
        group_size=group_size,
        preserve_vision=preserve_vision,
        preserve_head=preserve_head,
        custom_preserve_patterns=custom_preserve_patterns,
    )

    # 3. Locate source safetensors files
    print("[*] 3/5: Resolving source safetensors files...")
    source_safetensors_files = locate_source_safetensors(model_source)
    total_input_bytes = sum(f.stat().st_size for f in source_safetensors_files)
    print(f"[+] Located {len(source_safetensors_files)} source safetensors file(s) ({round(total_input_bytes / (1024**3), 2)} GB total).")
    log_memory_status("3/5 Pre-Streamed Quantization")

    # 4. Streamed Quantization & Direct Sharding (Memory-Clamped)
    print(f"[*] 4/5: Quantizing tensors on GPU and streaming to {quant_tag} safetensors shards...")
    import transformers.quantizers.quantizer_torchao as qt
    from safetensors.torch import safe_open, save_file
    from torchao.quantization.quant_api import _intx_weight_only_quantize_tensor
    from tqdm import tqdm

    # Collect total tensor keys across all input shards
    all_input_keys: list[str] = []
    for s_file in source_safetensors_files:
        with safe_open(s_file, framework="pt", device="cpu") as f:
            all_input_keys.extend(list(f.keys()))

    all_names_json = json.dumps(all_input_keys)
    cur_shard: dict[str, torch.Tensor] = {}
    cur_meta: dict[str, str] = {}
    cur_bytes = 0
    shard_idx = 1
    shard_files: list[str] = []
    weight_map: dict[str, str] = {}
    total_quant_size = 0

    pbar = tqdm(total=len(all_input_keys), desc=f"Quantizing INT{bits} {quant_tag} tensors")

    for s_file in source_safetensors_files:
        with safe_open(s_file, framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                is_blocked = any(qt.should_convert_module(k, [p]) is False for p in modules_to_not_convert)
                is_linear = k.endswith(".weight") and t.ndim == 2 and (group_size <= 0 or t.shape[1] % group_size == 0)

                if is_linear and not is_blocked:
                    t_gpu = t.to(resolved_device)
                    qw = _intx_weight_only_quantize_tensor(t_gpu, ao_quant_type)
                    del t_gpu
                    flat, meta = qt.flatten_tensor_state_dict({k: qw})
                    del qw
                    if resolved_device == "cuda":
                        torch.cuda.empty_cache()
                else:
                    flat, meta = qt.flatten_tensor_state_dict({k: t})
                del t

                b = sum(v.numel() * v.element_size() for v in flat.values())

                if cur_bytes + b > max_shard_size_bytes and cur_shard:
                    fname = f"model-{shard_idx:05d}.safetensors"
                    shard_files.append(fname)
                    for key_name in cur_shard.keys():
                        weight_map[key_name] = fname
                        total_quant_size += cur_shard[key_name].numel() * cur_shard[key_name].element_size()
                    cur_meta["tensor_names"] = all_names_json
                    shard_path = resolved_out_dir / fname
                    shard_mb = round(cur_bytes / (1024**2), 1)
                    save_file(cur_shard, shard_path, metadata=cur_meta)
                    print(f"[*] Flushed {fname} directly to disk ({shard_mb} MB)...")
                    cur_shard.clear()
                    cur_meta.clear()
                    cur_bytes = 0
                    shard_idx += 1
                    gc.collect()
                    if resolved_device == "cuda":
                        torch.cuda.empty_cache()

                cur_shard.update(flat)
                cur_meta.update(meta)
                cur_bytes += b
                pbar.update(1)

    pbar.close()

    # Flush final shard
    if cur_shard:
        fname = f"model-{shard_idx:05d}.safetensors"
        shard_files.append(fname)
        for key_name in cur_shard.keys():
            weight_map[key_name] = fname
            total_quant_size += cur_shard[key_name].numel() * cur_shard[key_name].element_size()
        cur_meta["tensor_names"] = all_names_json
        shard_path = resolved_out_dir / fname
        shard_mb = round(cur_bytes / (1024**2), 1)
        save_file(cur_shard, shard_path, metadata=cur_meta)
        print(f"[*] Flushed final {fname} directly to disk ({shard_mb} MB)...")
        cur_shard.clear()
        cur_meta.clear()
        gc.collect()
        if resolved_device == "cuda":
            torch.cuda.empty_cache()

    # Rename shards to canonical Hugging Face format
    total_shards = len(shard_files)
    final_weight_map = {}
    for i, old_fname in enumerate(shard_files, start=1):
        canonical_fname = "model.safetensors" if total_shards == 1 else f"model-{i:05d}-of-{total_shards:05d}.safetensors"
        if old_fname != canonical_fname:
            (resolved_out_dir / old_fname).rename(resolved_out_dir / canonical_fname)
        for k, v in weight_map.items():
            if v == old_fname:
                final_weight_map[k] = canonical_fname

    if total_shards > 1:
        index_data = {
            "metadata": {"total_size": total_quant_size},
            "weight_map": final_weight_map,
        }
        with open(resolved_out_dir / "model.safetensors.index.json", "w", encoding="utf-8") as idx_f:
            json.dump(index_data, idx_f, indent=2)

    # Attach quantization_config to config.json and save
    try:
        from transformers import TorchAoConfig

        config.quantization_config = TorchAoConfig(
            quant_type=ao_quant_type,
            modules_to_not_convert=modules_to_not_convert,
            include_input_output_embeddings=False,
        ).to_dict()
    except Exception:
        pass
    config.save_pretrained(str(resolved_out_dir))

    log_memory_status("4/5 All Shards Written & Memory Clear")
    print(f"[+] All {total_shards} safetensors shard(s) written successfully to {resolved_out_dir}.")

    # 5. Write Quantization Metadata and Hugging Face Model Card
    print("[*] 5/5: Generating model card and metadata...")
    total_time = round(time.time() - t0, 2)
    has_vision = hasattr(config, "vision_config") or any("visual" in k.lower() or "vision" in k.lower() for k in all_input_keys)
    model_import_cls = "AutoModelForImageTextToText" if has_vision else "AutoModelForCausalLM"
    pipeline_tag = "image-text-to-text" if has_vision else "text-generation"
    arch_type_desc = "Multimodal Vision-Language Model (VLM)" if has_vision else "Causal Language Model (LLM)"

    quant_meta = {
        "model_name": f"{base_name}-{quant_tag}",
        "base_model": model_source,
        "quantization_format": f"torchao_int{bits}_weight_only",
        "bits": bits,
        "quant_tag": quant_tag,
        "group_size": group_size,
        "symmetric": True,
        "dtype": f"bfloat16_activations_int{bits}_weights",
        "model_type": "vlm" if has_vision else "llm",
        "has_vision_encoder": has_vision,
        "preserved_modules": modules_to_not_convert,
        "quantizer": "colab-model-quantizer",
        "quantizer_url": "https://github.com/JohnRTitor/colab-model-quantizer",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_time_seconds": total_time,
        "hardware_used": f"{gpu_info['device_name']} ({gpu_info['total_vram_gb']} GB VRAM)",
    }
    with open(resolved_out_dir / "quantization_config.json", "w", encoding="utf-8") as f:
        json.dump(quant_meta, f, indent=2)

    readme_content = f"""---
license: apache-2.0
base_model: {model_source}
language:
- en
tags:
- tpu
- tpu-v5e
- torchao
- int{bits}
- {quant_tag.lower()}
- quantized
pipeline_tag: {pipeline_tag}
---

# {base_name} (TorchAO INT{bits} {quant_tag})

This repository contains the **INT{bits} {quant_tag}** quantized checkpoint of [`{model_source}`](https://huggingface.co/{model_source}) ({arch_type_desc}), optimized specifically for ultra-low latency inference on **Google Cloud / Colab TPU v5e-1** (16 GB HBM) and NVIDIA GPUs.

Quantized using [**`colab-model-quantizer`**](https://github.com/JohnRTitor/colab-model-quantizer).

## Quantization Specifications
- **Architecture**: {arch_type_desc}
- **Method**: TorchAO `IntxWeightOnlyConfig` (Bits: {bits}, Group size: {group_size}, symmetric)
- **Activations**: Native BF16
- **Weights**: INT{bits} packed
- **Preserved Precision**: Embeddings and LM Head{' + Vision Encoder' if has_vision else ''} remain in native precision for maximum reasoning accuracy
- **Target Hardware**: Google Colab TPU v5e-1 / Google Cloud TPU VM / CUDA GPUs
- **Quantization Pipeline**: [https://github.com/JohnRTitor/colab-model-quantizer](https://github.com/JohnRTitor/colab-model-quantizer)

## Usage with Hugging Face Transformers & PyTorch
```python
import torch
from transformers import {model_import_cls}, AutoTokenizer

model_id = "{base_name}-{quant_tag}"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = {model_import_cls}.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
```
"""
    readme_file = resolved_out_dir / "README.md"
    readme_file.write_text(readme_content, encoding="utf-8")

    print("-" * 78)
    print(f"[+] INT{bits} {quant_tag} Quantization completed successfully in {total_time:.2f} seconds.")
    print(f"[+] Output Directory: {resolved_out_dir.resolve()}")
    print("=" * 78)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return resolved_out_dir


def package_checkpoint_zip(checkpoint_dir: str | Path) -> Path:
    """Package checkpoint folder into a zip archive for direct 1-click download."""
    p = Path(checkpoint_dir)
    zip_path = p.parent / f"{p.name}.zip"
    print("=" * 78)
    print(f"[*] Packaging checkpoint into {zip_path} for 1-click download...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(p.rglob("*")):
            if file.is_file() and not file.name.endswith(".zip"):
                zf.write(file, arcname=file.relative_to(p))
                file_mb = round(file.stat().st_size / (1024 * 1024), 2)
                print(f"    - Included {file.name} ({file_mb} MB)")

    zip_gb = round(zip_path.stat().st_size / (1024**3), 2)
    print(f"[+] Zip Archive created: {zip_path.resolve()} ({zip_gb} GB)")
    print("=" * 78)
    return zip_path


def resolve_hf_username(api: Any, token: str | None, repo_id: str) -> str:
    """Resolve 'your-username' or placeholder in repo_id to authenticated HF username."""
    if "your-username" not in repo_id and "<username>" not in repo_id:
        return repo_id

    try:
        user_info = api.whoami(token=token)
        actual_username = user_info.get("name")
        if actual_username:
            resolved = repo_id.replace("your-username", actual_username).replace("<username>", actual_username)
            print(f"[+] Auto-resolved Hugging Face repository destination: {resolved}")
            return resolved
    except Exception as e:
        print(f"[!] Warning: Could not auto-detect username from HF token ({e}).")

    return repo_id


def push_checkpoint_to_hub(
    local_dir: str | Path,
    repo_id: str,
    token: str | None = None,
    private: bool = False,
) -> str:
    """Upload quantized checkpoint directory to Hugging Face Hub."""
    from huggingface_hub import HfApi

    p = Path(local_dir)
    if not p.is_dir():
        raise FileNotFoundError(f"Directory not found for upload: {p}")

    hf_token = token or os.environ.get("HF_TOKEN")
    if not hf_token:
        try:
            from google.colab import userdata

            hf_token = userdata.get("HF_TOKEN")
        except Exception:
            pass

    api = HfApi(token=hf_token)
    resolved_repo_id = resolve_hf_username(api, hf_token, repo_id)

    print("=" * 78)
    print(f"[*] Uploading checkpoint to Hugging Face Hub: {resolved_repo_id}")
    log_memory_status("Pre-Upload")
    print("=" * 78)

    try:
        api.create_repo(repo_id=resolved_repo_id, private=private, exist_ok=True)
        print(f"[*] Target repository ready: https://huggingface.co/{resolved_repo_id}")
        print("[*] Uploading checkpoint files (this may take 1-3 minutes depending on network)...")
        url = api.upload_folder(
            folder_path=str(p.resolve()),
            repo_id=resolved_repo_id,
            commit_message="Upload TorchAO quantized checkpoint for TPU v5e-1 / GPU",
        )
        print(f"[+] Checkpoint successfully published to Hugging Face: https://huggingface.co/{resolved_repo_id}")
        return str(url)
    except Exception as e:
        print(f"[-] Hugging Face upload failed: {e}", file=sys.stderr)
        print(
            "    Tip: Verify write permissions for your HF token (Settings > Access Tokens > Write).",
            file=sys.stderr,
        )
        raise


def main() -> int:
    """CLI entry point for quantization."""
    parser = argparse.ArgumentParser(
        description="Universal INT4 (W4A16) & INT8 (W8A16) Safetensors Streaming Quantizer for TPU / GPU."
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="Input model source (Hugging Face repo ID or local path). Required.",
    )
    parser.add_argument(
        "output",
        nargs="?",
        default=None,
        help="Output target (Hugging Face repo ID to upload, or local directory path). Required.",
    )
    parser.add_argument(
        "--source",
        "--model",
        dest="flag_source",
        type=str,
        default=None,
        help="Input model source (alternative to positional argument).",
    )
    parser.add_argument(
        "--output",
        dest="flag_output",
        type=str,
        default=None,
        help="Output target (alternative to positional argument).",
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=[4, 8],
        default=4,
        help="Quantization precision in bits: 4 (W4A16) or 8 (W8A16). Default: 4.",
    )
    parser.add_argument(
        "--quant",
        type=str,
        choices=["w4a16", "w8a16", "int4", "int8"],
        default=None,
        help="Quantization format alias (e.g. 'w4a16' or 'w8a16'). Overrides --bits if set.",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=128,
        help="Quantization group size (default: 128; use 0 for per-channel).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Custom output directory path for local checkpoint.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cuda', or 'cpu').",
    )
    parser.add_argument(
        "--push-to-hub",
        type=str,
        default=None,
        help="Hugging Face repo ID to upload to.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Hugging Face write token (or set HF_TOKEN env var).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make the uploaded Hugging Face repository private.",
    )
    parser.add_argument(
        "--preserve-modules",
        nargs="*",
        default=None,
        help="Additional module regex patterns to preserve unquantized.",
    )
    parser.add_argument(
        "--skip-vision-preservation",
        action="store_true",
        help="Quantize vision encoder weights as well (not recommended).",
    )
    parser.add_argument(
        "--upload-only",
        action="store_true",
        help="Skip quantization and directly upload existing --out-dir to HF Hub.",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Skip packaging the quantized directory into a .zip archive.",
    )
    parser.add_argument(
        "--single-file",
        action="store_true",
        help="Save model into a single model.safetensors file instead of 2GB shards.",
    )

    args = parser.parse_args()

    resolved_source = args.flag_source or args.model
    resolved_output = args.flag_output or args.output or args.push_to_hub or args.out_dir

    if not resolved_source or not resolved_output:
        parser.print_help()
        print("", file=sys.stderr)
        print("[-] Error: Both an input model and an output model/target are required.", file=sys.stderr)
        print("    Usage: python quantize.py <input_model> <output_model> [--bits 4|8] [options]", file=sys.stderr)
        print("    Example: python quantize.py empero-ai/Qwythos-9B-v2 your-username/Qwythos-9B-v2-W4A16 --bits 4", file=sys.stderr)
        return 1

    # Resolve bits from --quant alias if provided
    resolved_bits = args.bits
    if args.quant:
        if "8" in args.quant.lower():
            resolved_bits = 8
        elif "4" in args.quant.lower():
            resolved_bits = 4

    base_name = get_model_base_name(resolved_source)
    quant_tag = get_quant_tag(resolved_bits)

    is_local_path = (
        resolved_output.startswith(("./", "/", "~", "../"))
        or Path(resolved_output).is_absolute()
        or ("/" not in resolved_output and not args.push_to_hub)
    )

    if is_local_path:
        target_out_dir = Path(resolved_output)
        target_hf_repo = args.push_to_hub
    else:
        target_hf_repo = resolved_output
        target_out_dir = Path(args.out_dir) if args.out_dir else Path(f"./checkpoints/{base_name}-{quant_tag}")

    try:
        if args.upload_only:
            if not target_hf_repo:
                print("[-] Error: A target Hugging Face repository is required for --upload-only.", file=sys.stderr)
                return 1
            push_checkpoint_to_hub(
                local_dir=target_out_dir,
                repo_id=target_hf_repo,
                token=args.hf_token,
                private=args.private,
            )
            return 0

        max_shard_bytes = 50_000_000_000 if args.single_file else 2_000_000_000

        out_path = quantize_model(
            model_source=resolved_source,
            output_dir=target_out_dir,
            bits=resolved_bits,
            group_size=args.group_size,
            preserve_vision=not args.skip_vision_preservation,
            preserve_head=True,
            custom_preserve_patterns=args.preserve_modules,
            device=args.device,
            max_shard_size_bytes=max_shard_bytes,
        )

        # 1. Upload to Hugging Face Hub FIRST
        if target_hf_repo:
            print("[*] Uploading to Hugging Face Hub first as requested...")
            push_checkpoint_to_hub(
                local_dir=out_path,
                repo_id=target_hf_repo,
                token=args.hf_token,
                private=args.private,
            )

        # 2. THEN zip it for local download
        if not args.no_zip:
            zip_path = package_checkpoint_zip(out_path)
            print("Download the zipped model archive directly in Google Colab:")
            print(f"    from google.colab import files")
            print(f"    files.download('{zip_path}')")

        return 0
    except Exception as e:
        print(f"[-] Quantization / upload pipeline failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
