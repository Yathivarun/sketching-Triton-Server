"""
Pipeline Manager
Handles model loading, caching, and pipeline configuration
"""

import torch
from pathlib import Path
from typing import Tuple, Optional
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, LCMScheduler, AutoencoderTiny

# Import IP-Adapter if available
try:
    from ip_adapter.ip_adapter_faceid import IPAdapterFaceID
    FACEID_AVAILABLE = True
except ImportError:
    FACEID_AVAILABLE = False
    print("[WARN] IP-Adapter not available")

from config.server_config import (
    SD15_PATH,
    CONTROLNET_PATH,
    IP_ADAPTER_PATH,
    LORA_PATH,
    HF_LCM_LORA,
    HF_TAESD,
    FORCE_MPS
)

# Global model cache
_MODEL_CACHE = {
    'pipeline': None,
    'pipeline_config': None,
}


def _get_optimal_device(force_mps: bool = False) -> Tuple[str, torch.dtype]:
    """
    Auto-detect best available hardware
    
    Returns:
        (device, dtype) tuple
    """
    if force_mps or torch.backends.mps.is_available():
        print("[INFO] Using MPS (Metal Performance Shaders) for Mac")
        return "mps", torch.float32
    
    elif torch.cuda.is_available():
        print("[INFO] Using CUDA GPU with TF32 and XFormers")
        return "cuda", torch.float16
    
    else:
        print("[INFO] Using CPU (Warning: Slow)")
        return "cpu", torch.float32


def _verify_model_paths():
    """Verify that required model files exist"""
    missing = []
    
    if not SD15_PATH.exists():
        missing.append(f"SD 1.5: {SD15_PATH}")
    
    if not CONTROLNET_PATH.exists():
        missing.append(f"ControlNet: {CONTROLNET_PATH}")
    
    if missing:
        print("⚠️ WARNING: Missing model files:")
        for m in missing:
            print(f"  ✗ {m}")
        raise FileNotFoundError("Missing required model files. Please copy models to server.")


def load_pipeline(
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    load_lora: bool = False,
    lora_scale: float = 1.0,
    use_lcm: bool = True
) -> Tuple[StableDiffusionControlNetPipeline, bool]:
    """
    Load Stable Diffusion pipeline with ControlNet and optional LoRA
    
    Args:
        device: Target device ('cuda', 'mps', 'cpu'). Auto-detected if None.
        dtype: Data type. Auto-selected based on device if None.
        load_lora: Whether to load sketch LoRA
        lora_scale: LoRA strength
        use_lcm: Whether to use LCM (Latent Consistency Model) for fast inference
    
    Returns:
        (pipeline, lora_loaded) tuple
    """
    # Auto-detect device if not specified
    if device is None:
        device, dtype = _get_optimal_device(force_mps=FORCE_MPS)
    elif dtype is None:
        dtype = torch.float32 if device in ["cpu", "mps"] else torch.float16
    
    # Check cache
    config_key = f"{device}_{dtype}_{load_lora}_{lora_scale}_{use_lcm}"
    if (_MODEL_CACHE['pipeline'] is not None and 
        _MODEL_CACHE['pipeline_config'] == config_key):
        print("[INFO] Using cached pipeline")
        return _MODEL_CACHE['pipeline'], True
    
    print(f"[INFO] Loading pipeline on {device.upper()}...")
    
    # Verify models exist
    _verify_model_paths()
    
    # Load ControlNet
    controlnet = ControlNetModel.from_pretrained(
        str(CONTROLNET_PATH),
        torch_dtype=dtype
    )
    
    # Load Stable Diffusion pipeline
    if device == "mps":
        # Mac: No fp16 variant
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            str(SD15_PATH),
            controlnet=controlnet,
            torch_dtype=dtype,
            safety_checker=None,
            use_safetensors=True
        )
    else:
        # CUDA/CPU
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            str(SD15_PATH),
            controlnet=controlnet,
            torch_dtype=dtype,
            safety_checker=None,
            variant="fp16" if device == "cuda" else None,
            use_safetensors=True
        )
    
    # Enable XFormers (CUDA only)
    if device == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("[INFO] XFormers memory efficient attention enabled")
        except Exception as e:
            print(f"[WARN] XFormers not available: {e}")
    
    # Load Tiny VAE for LCM (faster decoding)
    if use_lcm:
        try:
            print("[INFO] Loading TAESD (Tiny VAE)...")
            pipe.vae = AutoencoderTiny.from_pretrained(HF_TAESD, torch_dtype=dtype)
        except Exception as e:
            print(f"[WARN] TAESD loading failed: {e}")
    
    # Load LoRAs
    lora_loaded = False
    if use_lcm:
        print("[INFO] Injecting LCM-LoRA...")
        try:
            # Load LCM LoRA
            pipe.load_lora_weights(HF_LCM_LORA)
            try:
                pipe.fuse_lora(lora_scale=1.0)
            except:
                pass
            
            # Load sketch style LoRA if requested
            if load_lora and LORA_PATH.exists():
                print(f"[INFO] Loading Style LoRA: {LORA_PATH.name}")
                pipe.load_lora_weights(str(LORA_PATH))
                try:
                    effective_scale = lora_scale * 1.3
                    pipe.fuse_lora(lora_scale=effective_scale)
                    lora_loaded = True
                except:
                    pass
            
            # Set LCM scheduler
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
            
        except Exception as e:
            print(f"[WARN] LCM setup failed: {e}")
    
    # Move to device
    pipe = pipe.to(device)
    
    # Mac optimization
    if device == "mps":
        pipe.enable_attention_slicing()
        print("[INFO] MPS attention slicing enabled")
    
    # Cache pipeline
    _MODEL_CACHE['pipeline'] = pipe
    _MODEL_CACHE['pipeline_config'] = config_key
    
    print(f"[INFO] ✓ Pipeline loaded successfully")
    return pipe, lora_loaded


def load_ip_adapter(pipe, device: str, dtype: torch.dtype):
    """
    Load IP-Adapter for face identity preservation
    
    Args:
        pipe: Loaded Stable Diffusion pipeline
        device: Target device
        dtype: Data type
    
    Returns:
        IPAdapterFaceID instance or None
    """
    if not FACEID_AVAILABLE:
        print("[WARN] IP-Adapter not available")
        return None
    
    if not IP_ADAPTER_PATH.exists():
        print(f"[WARN] IP-Adapter weights not found: {IP_ADAPTER_PATH}")
        return None
    
    try:
        print("[INFO] Loading IP-Adapter FaceID...")
        ip_adapter = IPAdapterFaceID(
            pipe,
            str(IP_ADAPTER_PATH),
            device,
            num_tokens=4,
            torch_dtype=dtype
        )
        print("[INFO] ✓ IP-Adapter loaded")
        return ip_adapter
    except Exception as e:
        print(f"[WARN] IP-Adapter loading failed: {e}")
        return None


def get_cached_pipeline():
    """
    Get cached pipeline if available
    
    Returns:
        Cached pipeline or None
    """
    return _MODEL_CACHE.get('pipeline')


def clear_pipeline_cache():
    """Clear cached pipeline to free memory"""
    _MODEL_CACHE['pipeline'] = None
    _MODEL_CACHE['pipeline_config'] = None
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print("[INFO] Pipeline cache cleared")