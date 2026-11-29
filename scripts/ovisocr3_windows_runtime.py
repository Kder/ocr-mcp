"""Local OvisOCR3 inference for the optional Windows ROCm companion."""

from __future__ import annotations

import os
import sys
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter


def enable_fla(cache_root, torch):
    import importlib.metadata
    import importlib.util
    import tempfile
    from importlib.machinery import ModuleSpec

    sdk = importlib.util.find_spec("_rocm_sdk_core")
    if sdk is None or sdk.origin is None:
        raise RuntimeError("--fla requires the Windows ROCm SDK packaged with PyTorch.")
    compiler = Path(sdk.origin).parent / "lib" / "llvm" / "bin" / "clang-cl.exe"
    if not compiler.is_file():
        raise RuntimeError(f"Cannot find the AMD clang-cl compiler at {compiler}")
    os.environ["CC"] = str(compiler)

    triton_cache = Path(os.environ.setdefault("TRITON_CACHE_DIR", str(cache_root / "triton"))).resolve()
    build_dir = triton_cache / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(build_dir)

    import triton

    target = triton.runtime.driver.active.get_current_target()
    if target.backend != "hip":
        raise RuntimeError(f"--fla requires a HIP Triton target, got {target}.")

    if not torch.distributed.is_available():
        spec = importlib.util.find_spec("fla")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("--fla requires the installed fla-core package.")
        root = Path(spec.submodule_search_locations[0])
        # Load the operator modules without the initializers that import
        # distributed-only layers on Windows PyTorch builds.
        for name in ("fla", "fla.ops", "fla.modules", "fla.modules.norm"):
            package_spec = ModuleSpec(name, loader=None, is_package=True)
            package_spec.submodule_search_locations = [str(root.joinpath(*name.split(".")[1:]))]
            package = importlib.util.module_from_spec(package_spec)
            sys.modules[name] = package
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(sys.modules[parent], child, package)
        sys.modules["fla"].__version__ = importlib.metadata.version("fla-core")

    # Import FLA before Transformers binds its Gated DeltaNet implementations.
    from fla.modules.causal_conv1d.ops import causal_conv1d_fwd, causal_conv1d_update
    from fla.ops import gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5

    torch_conv = modeling_qwen3_5.causal_conv1d_fn
    torch_update = modeling_qwen3_5.causal_conv1d_update

    def fla_conv(hidden_states, weight, bias=None, activation=None, **kwargs):
        if activation not in (None, "silu", "swish"):
            return torch_conv(hidden_states, weight, bias, activation, **kwargs)
        x = hidden_states.transpose(1, 2).to(weight.dtype)
        result, _ = causal_conv1d_fwd(x, weight.contiguous(), bias, None, activation=activation)
        return result.transpose(1, 2).to(hidden_states.dtype)

    def fla_update(hidden_states, conv_state, weight, bias=None, activation=None):
        if (
            hidden_states.shape[-1] != 1
            or conv_state.shape[-1] != weight.shape[-1]
            or not conv_state.is_contiguous()
            or activation not in (None, "silu", "swish")
        ):
            return torch_update(hidden_states, conv_state, weight, bias, activation)
        x = hidden_states.transpose(1, 2).to(weight.dtype)
        result, _ = causal_conv1d_update(x, conv_state, weight=weight.contiguous(), bias=bias, activation=activation)
        return result.transpose(1, 2).to(hidden_states.dtype)

    modeling_qwen3_5.causal_conv1d_fn = fla_conv
    modeling_qwen3_5.causal_conv1d_update = fla_update
    print(f"FLA {gated_delta_rule.__package__} / Triton HIP {target.arch}", file=sys.stderr)


def configure_miopen(cache_root: Path) -> None:
    sdk = find_spec("_rocm_sdk_libraries_gfx1151")
    if sdk is not None and sdk.origin is not None:
        packaged_db = Path(sdk.origin).parent / "share" / "miopen" / "db"
        database = Path(os.environ.get("MIOPEN_SYSTEM_DB_PATH", packaged_db))
        metadata = database / "gfx1151_ConvHipImplicitGemm3DGroupFwdXdlops_metadata.tn.model"
        if not metadata.is_file():
            os.environ.setdefault("MIOPEN_DEBUG_3D_CONV_IMPLICIT_GEMM_HIP_FWD_XDLOPS_AI_HEUR", "0")

    for variable, subdirectory in (
        ("MIOPEN_USER_DB_PATH", "db"),
        ("MIOPEN_CUSTOM_CACHE_DIR", "kernels"),
    ):
        cache_dir = cache_root / subdirectory
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(cache_dir)


class WindowsOvisOCR3:
    def __init__(self, model_dir: Path, cache_root: Path, *, max_pixels: int, gpu_dtype: str, fla: bool) -> None:
        if not (model_dir / "model.safetensors").is_file():
            raise ValueError(f"Cannot find model.safetensors in {model_dir}")
        configure_miopen(cache_root)

        import torch

        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("The model interpreter must have Windows ROCm PyTorch and an available AMD GPU.")
        self.torch = torch
        self.device = torch.device("cuda:0")
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[gpu_dtype]
        print(f"{torch.cuda.get_device_name(self.device)} / HIP {torch.version.hip} / {dtype}", file=sys.stderr)
        if fla:
            enable_fla(cache_root, torch)

        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.image_processor = Qwen2VLImageProcessorPil.from_pretrained(model_dir, local_files_only=True)
        self.model = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                model_dir, dtype=dtype, attn_implementation="eager", local_files_only=True
            )
            .to(self.device)
            .eval()
        )
        self.image_token_id = self.model.config.image_token_id
        self.image_token = self.tokenizer.convert_ids_to_tokens(self.image_token_id)
        self.max_pixels = max_pixels
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos or ())

        self.prompts = {}
        for stock, task in (
            ("Extract all text from this image.", "plain_ocr"),
            ("Convert this page to Markdown.", "document_markdown"),
        ):
            prompt_file = model_dir / "prompts" / f"{task}.txt"
            if prompt_file.is_file():
                self.prompts[stock] = prompt_file.read_text(encoding="utf-8")

    def complete(self, images, prompt: str, max_tokens: int) -> tuple[str, str, int, int]:
        torch = self.torch
        visual = self.image_processor(
            images=images,
            size={"shortest_edge": 448**2, "longest_edge": self.max_pixels},
            return_tensors="pt",
        )
        if len(images) == 1:
            prompt = self.prompts.get(prompt, prompt)
        messages = [
            {"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

        patch_counts = [int(grid.prod()) // self.image_processor.merge_size**2 for grid in visual["image_grid_thw"]]
        prompt_parts = rendered.split(self.image_token)
        if len(prompt_parts) != len(patch_counts) + 1:
            raise ValueError("The chat template must provide one placeholder per input image.")
        rendered = prompt_parts[0] + "".join(
            self.image_token * count + part for count, part in zip(patch_counts, prompt_parts[1:], strict=True)
        )
        inputs = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        positions = inputs["input_ids"].eq(self.image_token_id)
        if positions.sum().item() != sum(patch_counts):
            raise ValueError("Image placeholders do not match the visual inputs.")
        inputs["mm_token_type_ids"] = positions.to(torch.int32)
        inputs.update(visual)
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        input_tokens = inputs["input_ids"].shape[1]

        started = perf_counter()
        with torch.inference_mode():
            sequence = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, temperature=1.0)
        ids = sequence[0, input_tokens:].tolist()
        elapsed = perf_counter() - started
        print(f"OvisOCR3 generated {len(ids)} tokens in {elapsed:.2f}s", file=sys.stderr)
        finish_reason = "length" if len(ids) == max_tokens and ids[-1] not in self.eos_ids else "stop"
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return text, finish_reason, input_tokens, len(ids)
