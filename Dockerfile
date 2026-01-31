FROM nvcr.io/nvidia/tritonserver:25.11-py3

# System deps for OpenCV / rembg
RUN apt-get update && apt-get install -y libgl1 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Copy requirements
COPY requirements.txt /workspace/requirements.txt
COPY models/sketch_generator/1/requirements.txt /workspace/model_requirements.txt

# ---- Install Torch FIRST (locked) ----
RUN python3 -m pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0

# ---- Install xformers AFTER torch ----
RUN python3 -m pip install --no-cache-dir xformers==0.0.23.post1

# ---- Install rest (torch/xformers removed from model req) ----
RUN python3 -m pip install --no-cache-dir -r /workspace/requirements.txt && \
    python3 -m pip install --no-cache-dir -r /workspace/model_requirements.txt

# Start Triton
CMD ["tritonserver", "--model-repository=/models"]

