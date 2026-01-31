"""
Triton Server Configuration
Central configuration for all server paths and settings
"""

from pathlib import Path

# ============================================================================
# DIRECTORY PATHS
# ============================================================================

# Base directory (triton_server/)
BASE_DIR = Path(__file__).parent.parent

# Model paths (generation models only)
MODELS_DIR = BASE_DIR / "weights"
SD15_PATH = MODELS_DIR / "stable-diffusion-v1-5"
CONTROLNET_PATH = MODELS_DIR / "controlnet" / "control_v11p_sd15_lineart"
LORA_PATH = BASE_DIR / "loras" / "Pencil_Sketch_by_vizsumit.safetensors"
IP_ADAPTER_PATH = BASE_DIR / "ip_adapter" / "ip-adapter-faceid_sd15.bin"

# Scene composition
SCENES_DIR = BASE_DIR / "inputs" / "scenes"
CROPS_CONFIG_PATH = BASE_DIR / "config" / "crops.json"

# Temporary storage
TEMP_UPLOAD_DIR = BASE_DIR / "inputs" / "temp_uploads"
OUTPUT_DIR = BASE_DIR / "outputs" / "generated_sketches"

# ============================================================================
# CACHE SETTINGS
# ============================================================================

CACHE_MAX_ITEMS = 5  # Maximum number of person IDs to keep cached

# ============================================================================
# MODEL SETTINGS
# ============================================================================

# Hugging Face fallback paths (if local models don't exist)
HF_LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"
HF_TAESD = "madebyollin/taesd"

# Device settings
FORCE_MPS = False  # Set to True to force Apple Silicon MPS backend

# ============================================================================
# GENERATION DEFAULTS
# ============================================================================

DEFAULT_USE_LORA = True
DEFAULT_FACEID_STRENGTH = 0.85
DEFAULT_USE_LCM = True
DEFAULT_LORA_SCALE = 1.0

# ============================================================================
# ENSURE DIRECTORIES EXIST
# ============================================================================

def ensure_directories():
    """Create all required directories if they don't exist"""
    dirs = [
        TEMP_UPLOAD_DIR,
        OUTPUT_DIR,
        SCENES_DIR,
        MODELS_DIR
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

# Auto-create on import
ensure_directories()