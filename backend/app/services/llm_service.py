"""LLM Service managing model loading, ChatML templating, and CPU inference."""

import gc
import os
import time
from typing import Optional, Tuple
import psutil

from backend.app.core.config import settings

# Lazy imports for heavy ML libraries to keep API start fast
torch = None
AutoTokenizer = None
AutoModelForCausalLM = None


def _ensure_torch_imported():
    global torch, AutoTokenizer, AutoModelForCausalLM
    if torch is None:
        import torch as _torch
        from transformers import AutoTokenizer as _AutoTokenizer, AutoModelForCausalLM as _AutoModelForCausalLM

        torch = _torch
        AutoTokenizer = _AutoTokenizer
        AutoModelForCausalLM = _AutoModelForCausalLM


DEFAULT_SYSTEM_PROMPT = (
    "You are ReliQ, an authoritative and factual AI assistant specializing in "
    "Computer Networks. Answer technical networking questions accurately, "
    "concisely, and according to official protocol specifications. If you do not "
    "have verified knowledge to answer accurately, state so clearly."
)


class LLMService:
    """Manages the lifecycle and inference of the Small Language Model."""

    def __init__(self):
        self.model_name: str = settings.BASE_MODEL_NAME
        self.tokenizer = None
        self.model = None
        self.is_loaded: bool = False
        self.device: str = settings.MODEL_DEVICE
        self.quantization_enabled: bool = settings.ENABLE_DYNAMIC_QUANTIZATION
        self.active_adapter_name: Optional[str] = None
        self.active_adapter_path: Optional[str] = None

    def get_memory_usage_mb(self) -> float:
        """Return memory used by the current process in Megabytes (MB)."""
        process = psutil.Process(os.getpid())
        return round(process.memory_info().rss / (1024 * 1024), 2)

    def load_model(self, model_name: Optional[str] = None) -> bool:
        """Load tokenizer and model weights into memory on CPU with optional dynamic quantization."""
        if self.is_loaded and (model_name is None or model_name == self.model_name):
            return True

        _ensure_torch_imported()
        target_model = model_name or self.model_name

        print(f"[LLMService] Loading model '{target_model}' on device '{self.device}'...")
        start_time = time.perf_counter()

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(target_model)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Load model in float32 or bfloat16 for CPU
            loaded_model = AutoModelForCausalLM.from_pretrained(
                target_model,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            )

            # Apply dynamic quantization on linear layers if enabled to cut RAM and speed up CPU inference
            if self.quantization_enabled:
                print("[LLMService] Applying dynamic int8 quantization on Linear layers...")
                try:
                    loaded_model = torch.ao.quantization.quantize_dynamic(
                        loaded_model, {torch.nn.Linear}, dtype=torch.qint8
                    )
                    print("[LLMService] Dynamic quantization applied successfully.")
                except Exception as q_err:
                    print(f"[LLMService] Dynamic quantization skipped (reason: {q_err}). Using raw weights.")

            loaded_model.eval()
            self.model = loaded_model
            self.model_name = target_model
            self.is_loaded = True

            load_elapsed = round(time.perf_counter() - start_time, 2)
            print(
                f"[LLMService] Model '{target_model}' successfully loaded in {load_elapsed}s. "
                f"Process RAM: {self.get_memory_usage_mb()} MB."
            )
            return True

        except Exception as e:
            print(f"[LLMService] Error loading model '{target_model}': {str(e)}")
            self.unload_model()
            if target_model != settings.FALLBACK_MODEL_NAME:
                print(f"[LLMService] Falling back to '{settings.FALLBACK_MODEL_NAME}'...")
                try:
                    return self.load_model(settings.FALLBACK_MODEL_NAME)
                except Exception as fb_err:
                    print(f"[LLMService] Fallback also failed: {fb_err}")
            raise e

    def unload_model(self):
        """Free model weights from memory and trigger garbage collection."""
        self.model = None
        self.tokenizer = None
        self.is_loaded = False
        self.active_adapter_name = None
        self.active_adapter_path = None
        gc.collect()
        if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[LLMService] Model unloaded. Process RAM: {self.get_memory_usage_mb()} MB.")

    def load_adapter(self, adapter_path: str, adapter_name: Optional[str] = None) -> bool:
        """Attach a fine-tuned LoRA adapter to the loaded base model."""
        from pathlib import Path

        # Resolve relative paths against workspace root
        path_obj = Path(adapter_path)
        if not path_obj.is_absolute():
            workspace = Path(__file__).resolve().parents[3]
            path_obj = workspace / adapter_path

        if not path_obj.exists():
            raise FileNotFoundError(f"Adapter directory not found at {path_obj}")

        if not self.is_loaded:
            self.load_model()

        _ensure_torch_imported()
        from peft import PeftModel

        print(f"[LLMService] Loading LoRA adapter from {path_obj}...")
        start_time = time.perf_counter()

        # If an adapter was already active, revert to base model first
        if hasattr(self.model, "get_base_model"):
            self.model = self.model.get_base_model()

        self.model = PeftModel.from_pretrained(self.model, str(path_obj))
        self.model.eval()

        self.active_adapter_name = adapter_name or path_obj.name
        self.active_adapter_path = str(path_obj)
        elapsed = round(time.perf_counter() - start_time, 2)
        print(f"[LLMService] Attached LoRA adapter '{self.active_adapter_name}' in {elapsed}s.")
        return True

    def unload_adapter(self) -> bool:
        """Detach any active LoRA adapter and restore pure base model."""
        if hasattr(self.model, "get_base_model"):
            self.model = self.model.get_base_model()
            print(f"[LLMService] Detached adapter '{self.active_adapter_name}'. Base model restored.")
        self.active_adapter_name = None
        self.active_adapter_path = None
        return True

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Tuple[str, float, int]:
        """Generate response given a user prompt and optional system prompt.

        Returns:
            Tuple of (generated_answer, latency_ms, tokens_generated)
        """
        if not self.is_loaded:
            self.load_model()

        _ensure_torch_imported()

        sys_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        max_tokens = max_new_tokens or settings.MAX_NEW_TOKENS
        temp = temperature if temperature is not None else settings.DEFAULT_TEMPERATURE
        nucleus_p = top_p if top_p is not None else settings.DEFAULT_TOP_P

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ]

        # Format input using native ChatML chat template
        formatted_input = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self.tokenizer(formatted_input, return_tensors="pt").to(self.device)
        input_token_len = inputs.input_ids.shape[1]

        start_time = time.perf_counter()

        generation_kwargs = {
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        if temp > 0.0:
            generation_kwargs["do_sample"] = True
            generation_kwargs["temperature"] = temp
            generation_kwargs["top_p"] = nucleus_p
        else:
            generation_kwargs["do_sample"] = False

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **generation_kwargs)

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        # Slice novel generated tokens beyond prompt tokens
        generated_token_ids = outputs[0][input_token_len:]
        tokens_generated = len(generated_token_ids)
        answer = self.tokenizer.decode(generated_token_ids, skip_special_tokens=True).strip()

        return answer, latency_ms, tokens_generated


# Singleton service instance
llm_service = LLMService()
