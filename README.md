# Triton Sketch Generator Server

Backend server for sketch generation using NVIDIA Triton Inference Server.

## Architecture

```
ubuntu@basil-B560M-GAMING-HD:~/WPU/wpu-demo/triton/triton_server$ tree
.
├── config
│   ├── crops.json
│   ├── __pycache__
│   │   └── server_config.cpython-312.pyc
│   └── server_config.py
├── core
│   ├── config
│   ├── core
│   ├── generate_core.py
│   ├── __init__.py
│   ├── inputs
│   ├── ip_adapter
│   ├── loras
│   ├── models
│   ├── outputs
│   ├── pipeline_manager.py
│   ├── __pycache__
│   │   ├── generate_core.cpython-312.pyc
│   │   ├── __init__.cpython-312.pyc
│   │   ├── pipeline_manager.cpython-312.pyc
│   │   └── scene_composer.cpython-312.pyc
│   ├── scene_composer.py
│   ├── utils
│   └── weights
├── Dockerfile
├── inputs
│   ├── scenes
│   │   ├── 10.png
│   │   ├── 1.png
│   │   ├── 2.png
│   │   ├── 3.png
│   │   ├── 4.png
│   │   ├── 5.png
│   │   ├── 6.png
│   │   ├── 7.png
│   │   ├── 8.png
│   │   └── 9.png
│   └── temp_uploads
├── ip_adapter
│   ├── attention_processor_faceid.py
│   ├── attention_processor.py
│   ├── custom_pipelines.py
│   ├── __init__.py
│   ├── ip_adapter_faceid.py
│   ├── ip-adapter-faceid_sd15.bin
│   ├── ip_adapter_faceid_separate.py
│   ├── ip_adapter.py
│   ├── __pycache__
│   │   ├── attention_processor.cpython-312.pyc
│   │   ├── attention_processor_faceid.cpython-312.pyc
│   │   ├── __init__.cpython-312.pyc
│   │   ├── ip_adapter.cpython-312.pyc
│   │   ├── ip_adapter_faceid.cpython-312.pyc
│   │   ├── resampler.cpython-312.pyc
│   │   └── utils.cpython-312.pyc
│   ├── resampler.py
│   ├── sd3_attention_processor.py
│   ├── test_resampler.py
│   └── utils.py
├── loras
│   └── Pencil_Sketch_by_vizsumit.safetensors
├── models
│   └── sketch_generator
│       ├── 1
│       │   ├── model.py
│       │   ├── __pycache__
│       │   │   └── model.cpython-312.pyc
│       │   └── requirements.txt
│       └── config.pbtxt
├── outputs
│   └── generated_sketches
│       ├── 1
│       │   ├── 1_cutout.png
│       │   ├── 1_face_sketch.jpg
│       │   ├── 1_scene_10.jpg
│       │   ├── 1_scene_1.jpg
│       │   ├── 1_scene_2.jpg
│       │   ├── 1_scene_3.jpg
│       │   ├── 1_scene_4.jpg
│       │   ├── 1_scene_5.jpg
│       │   ├── 1_scene_6.jpg
│       │   ├── 1_scene_7.jpg
│       │   ├── 1_scene_8.jpg
│       │   ├── 1_scene_9.jpg
│       │   └── 1-sketch.jpg
│       ├── 11
│       │   ├── 11_face_sketch.jpg
│       │   └── 11-sketch.jpg
│       ├── 12
│       │   ├── 12_face_sketch.jpg
│       │   └── 12-sketch.jpg
│       ├── 3
│       │   ├── 3_face_sketch.jpg
│       │   └── 3-sketch.jpg
│       └── 9
│           ├── 9_face_sketch.jpg
│           └── 9-sketch.jpg
├── preprocessed_data
│   ├── input1
│   │   ├── body_edges.png
│   │   ├── enhanced.jpg
│   │   ├── face_cropped.jpg
│   │   ├── face_edges.png
│   │   ├── face_embedding.npy
│   │   └── metadata.json
│   ├── input6
│   │   ├── body_edges.png
│   │   ├── enhanced.jpg
│   │   ├── face_cropped.jpg
│   │   ├── face_edges.png
│   │   ├── face_embedding.npy
│   │   └── metadata.json
│   └── test6
│       ├── body_edges.png
│       ├── enhanced.jpg
│       ├── face_cropped.jpg
│       ├── face_edges.png
│       ├── face_embedding.npy
│       └── metadata.json
├── README.md
├── requirements.txt
├── scripts
│   ├── cleanup_cache.py
│   └── test_inference.py
├── triton.log
├── utils
│   ├── file_manager.py
│   ├── image_utils.py
│   ├── __init__.py
│   ├── __pycache__
│   │   ├── file_manager.cpython-312.pyc
│   │   ├── image_utils.cpython-312.pyc
│   │   ├── __init__.cpython-312.pyc
│   │   └── response_builder.cpython-312.pyc
│   └── response_builder.py
└── weights
    ├── controlnet
    │   └── control_v11p_sd15_lineart
    │       ├── config.json
    │       └── diffusion_pytorch_model.safetensors
    ├── insightface
    │   └── models
    │       └── antelopev2
    │           ├── 1k3d68.onnx
    │           ├── 2d106det.onnx
    │           ├── genderage.onnx
    │           ├── glintr100.onnx
    │           └── scrfd_10g_bnkps.onnx
    └── stable-diffusion-v1-5
        ├── feature_extractor
        │   └── preprocessor_config.json
        ├── model_index.json
        ├── scheduler
        │   └── scheduler_config.json
        ├── text_encoder
        │   ├── config.json
        │   └── model.fp16.safetensors
        ├── tokenizer
        │   ├── merges.txt
        │   ├── special_tokens_map.json
        │   ├── tokenizer_config.json
        │   └── vocab.json
        ├── unet
        │   ├── config.json
        │   └── diffusion_pytorch_model.fp16.safetensors
        └── vae
            ├── config.json
            └── diffusion_pytorch_model.fp16.safetensors

50 directories, 118 files

```

## Prerequisites

- **NVIDIA GPU** with 8GB+ VRAM
- **CUDA 11.8+** or **CUDA 12.x**
- **Python 3.10+**
- **NVIDIA Triton Inference Server 2.40+**

## Installation

### 1. Install Dependencies

```bash
cd triton_server

# Install PyTorch with CUDA support first
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
pip install -r requirements.txt
```

### 2. Copy Required Assets from Client

Copy these folders from the client directory:

```bash
# From client root to triton_server/

# IP-Adapter
cp -r ip_adapter/ triton_server/ip_adapter/

# LoRA weights
cp -r loras/ triton_server/loras/

# Generation models
cp -r models/stable-diffusion-v1-5/ triton_server/models/
cp -r models/controlnet/ triton_server/models/

# Scene backgrounds and config
mv inputs/scenes/ triton_server/inputs/
cp config/crops.json triton_server/config/
```

### 3. Verify Model Structure

Your `models/` directory should look like:

```
triton_server/models/
├── sketch_generator/           # Triton model (already created)
│   ├── config.pbtxt
│   └── 1/
├── stable-diffusion-v1-5/     # Copied from client
│   ├── unet/
│   ├── vae/
│   ├── text_encoder/
│   └── ...
└── controlnet/                 # Copied from client
    └── control_v11p_sd15_lineart/
```

## Running the Server

### Method 1: Docker (Recommended)

```bash
# Pull Triton image
docker pull nvcr.io/nvidia/tritonserver:24.01-py3

# Run Triton server
docker run --gpus=1 --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/models:/models \
  -v $(pwd)/core:/core \
  -v $(pwd)/utils:/utils \
  -v $(pwd)/config:/config \
  -v $(pwd)/inputs:/inputs \
  -v $(pwd)/outputs:/outputs \
  -v $(pwd)/ip_adapter:/ip_adapter \
  -v $(pwd)/loras:/loras \
  nvcr.io/nvidia/tritonserver:24.01-py3 \
  tritonserver --model-repository=/models
```

### Method 2: Native Installation

1. Install Triton Server: https://github.com/triton-inference-server/server/releases
2. Run:

```bash
tritonserver --model-repository=/path/to/triton_server/models
```

## Testing

### Test Standalone (Without Client)

```bash
# Test with preprocessed data from client
python scripts/test_inference.py /path/to/client/preprocessed_data/1001/

# Or specify input ID explicitly
python scripts/test_inference.py /path/to/preprocessed/1001/ --input-id 1001
```

### Test via HTTP API

```bash
# Check server health
curl http://localhost:8000/v2/health/ready

# Check model status
curl http://localhost:8000/v2/models/sketch_generator/ready
```

## Cache Management

The server automatically maintains a cache of the 5 most recent generations.

### Manual Cache Cleanup

```bash
# Show cache statistics
python scripts/cleanup_cache.py --stats

# Dry run (show what would be deleted)
python scripts/cleanup_cache.py --dry-run

# Clean cache (keep 5 most recent)
python scripts/cleanup_cache.py

# Custom max items
python scripts/cleanup_cache.py --max-items 10
```

### Automated Cleanup (Cron)

```bash
# Add to crontab for daily cleanup at 2 AM
0 2 * * * cd /path/to/triton_server && python scripts/cleanup_cache.py
```

## Configuration

Edit `config/server_config.py`:

```python
# Cache settings
CACHE_MAX_ITEMS = 5  # Maximum cached person IDs

# Model paths
SD15_PATH = MODELS_DIR / "stable-diffusion-v1-5"
CONTROLNET_PATH = MODELS_DIR / "controlnet/control_v11p_sd15_lineart"
LORA_PATH = BASE_DIR / "loras/Pencil_Sketch_by_vizsumit.safetensors"

# Scene composition
SCENES_DIR = BASE_DIR / "inputs/scenes"
CROPS_CONFIG_PATH = BASE_DIR / "config/crops.json"
```

## API Specification

### Request Format

**Endpoint:** `POST http://localhost:8000/v2/models/sketch_generator/infer`

**Payload:**
```json
{
  "input_id": "1001",
  "params": {
    "use_lora": true,
    "faceid_strength": 0.85,
    "use_lcm": true
  },
  "files": {
    "enhanced.jpg": "base64_encoded_data...",
    "body_edges.png": "base64_encoded_data...",
    "metadata.json": "base64_encoded_data...",
    "face_cropped.jpg": "base64_encoded_data...",
    "face_edges.png": "base64_encoded_data...",
    "face_embedding.npy": "base64_encoded_data..."
  }
}
```

### Response Format

**Success:**
```json
{
  "status": "success",
  "outputs": {
    "sketch": "base64_encoded_jpeg...",
    "cutout": "base64_encoded_png...",
    "face_sketch": "base64_encoded_jpeg...",
    "scenes": {
      "1": "base64_encoded_jpeg...",
      "2": "base64_encoded_jpeg...",
      "3": "base64_encoded_jpeg...",
      "4": "base64_encoded_jpeg..."
    }
  }
}
```

**Error:**
```json
{
  "status": "error",
  "error_type": "validation_error",
  "error": "Missing required file: enhanced.jpg"
}
```

## Monitoring

### Check Logs

```bash
# Docker
docker logs <container_id>

# Native
# Logs printed to stdout
```

### GPU Monitoring

```bash
# Watch GPU usage
watch -n 1 nvidia-smi

# Check VRAM usage
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

## Troubleshooting

### Model Not Found

```
Error: Model 'sketch_generator' is not ready
```

**Solution:** Check that `models/sketch_generator/` exists and contains `config.pbtxt` and `1/model.py`

### CUDA Out of Memory

```
RuntimeError: CUDA out of memory
```

**Solution:** 
- Ensure GPU has 8GB+ VRAM
- Close other GPU processes
- Reduce batch size (already set to 1)

### Missing Dependencies

```
ModuleNotFoundError: No module named 'diffusers'
```

**Solution:** Install dependencies in the Triton container or Python environment

### Pipeline Warmup Failed

```
[INIT] ⚠️ Pipeline warmup failed
```

**Solution:** This is non-critical. Pipeline will load on first request. Check that model files exist.

## Performance

- **First Request:** ~10-15s (model loading)
- **Subsequent Requests:** ~20-40s (generation only)
- **VRAM Usage:** ~6-8GB

## Development

### Adding New Features

1. Update core logic in `core/`
2. Modify utilities in `utils/`
3. Restart Triton server to reload model

### Debugging

Set environment variable for verbose logging:
```bash
export TRITON_SERVER_LOG_LEVEL=1
```

## License

MIT

```
T1:
docker rm -f wpu-triton

docker run --gpus all -it \
--name wpu-triton \
-p 9000:8000 \
-p 9001:8001 \
-p 9002:8002 \
-v $(pwd)/models:/models \
-v $(pwd)/core:/core \
-v $(pwd)/utils:/utils \
-v $(pwd)/config:/config \
-v $(pwd)/inputs:/inputs \
-v $(pwd)/outputs:/outputs \
-v $(pwd)/ip_adapter:/ip_adapter \
-v $(pwd)/loras:/loras \
-v $(pwd)/weights:/weights \
--shm-size=2g \
wpu-triton:25.11 bash

T2:

docker exec -it wpu-triton bash

apt-get update
apt-get install -y libgl1

T1:

tritonserver --model-repository=/models --log-verbose=1
```

```
uvicorn app:app --host 0.0.0.0 --port 9005

docker rm -f wpu-triton

docker run --gpus all \
--name wpu-triton \
-p 9000:8000 \
-p 9001:8001 \
-p 9002:8002 \
-v $(pwd)/models:/models \
-v $(pwd)/core:/core \
-v $(pwd)/utils:/utils \
-v $(pwd)/config:/config \
-v $(pwd)/inputs:/inputs \
-v $(pwd)/outputs:/outputs \
-v $(pwd)/ip_adapter:/ip_adapter \
-v $(pwd)/loras:/loras \
-v $(pwd)/weights:/weights \
--shm-size=2g \
wpu-triton:25.11 tritonserver \
--model-repository=/models \
--log-verbose=1

docker build -t wpu-triton:25.11 -f Dockerfile .

docker build --no-cache -t wpu-triton:25.11 -f Dockerfile .

```
