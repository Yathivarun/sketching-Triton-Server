"""
Triton Python Backend for Sketch Generator
Handles inference requests from client
"""

import sys
from pathlib import Path

sys.path.insert(0, "/")
repo_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo_root))

import json
import traceback
import numpy as np
import triton_python_backend_utils as pb_utils

# Import server modules
from core.generate_core import generate_sketch_from_assets
from utils.file_manager import save_uploaded_files, cleanup_temp_files, manage_cache
from utils.response_builder import (
    build_success_response,
    build_error_response,
    validate_request_payload
)
from config.server_config import (
    TEMP_UPLOAD_DIR,
    OUTPUT_DIR,
    SCENES_DIR,
    CROPS_CONFIG_PATH,
    CACHE_MAX_ITEMS
)


class TritonPythonModel:
    """
    Triton Python Backend Model Class

    Required methods:
    - initialize(args): Called once on model load
    - execute(requests): Called for each inference request
    - finalize(): Called on model unload
    """

    def initialize(self, args):
        """
        Initialize model on server startup

        Args:
            args: Dictionary containing model configuration
        """
        print("\n" + "=" * 80)
        print("SKETCH GENERATOR MODEL INITIALIZING".center(80))
        print("=" * 80)

        # Parse model config
        self.model_config = json.loads(args["model_config"])

        # Get output config
        output_config = pb_utils.get_output_config_by_name(
            self.model_config, "OUTPUT"
        )

        # Convert Triton types to numpy types
        self.output_dtype = pb_utils.triton_string_to_numpy(
            output_config["data_type"]
        )

        print(f"[INIT] Model Name: {self.model_config['name']}")
        print(f"[INIT] Max Batch Size: {self.model_config['max_batch_size']}")
        print(f"[INIT] Output Directory: {OUTPUT_DIR}")
        print(f"[INIT] Scenes Directory: {SCENES_DIR}")
        print(f"[INIT] Cache Max Items: {CACHE_MAX_ITEMS}")

        # Ensure directories exist
        TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # Warmup: Load pipeline on initialization
        print("\n[INIT] Warming up pipeline...")
        try:
            from core.pipeline_manager import load_pipeline
            pipe, _ = load_pipeline(use_lcm=True, load_lora=True)
            print("[INIT] ✓ Pipeline loaded and cached")
        except Exception as e:
            print(f"[INIT] ⚠️  Pipeline warmup failed: {e}")
            print("[INIT] Pipeline will load on first request")

        print("=" * 80)
        print("SKETCH GENERATOR MODEL READY".center(80))
        print("=" * 80 + "\n")

    def execute(self, requests):
        """
        Execute inference for batch of requests

        Args:
            requests: List of pb_utils.InferenceRequest

        Returns:
            List of pb_utils.InferenceResponse
        """
        responses = []

        for request in requests:
            try:
                # Get input tensor
                input_tensor = pb_utils.get_input_tensor_by_name(request, "INPUT")
                input_data = input_tensor.as_numpy()[0]

                # Decode JSON payload safely (Triton TYPE_STRING comes as numpy bytes)
                if isinstance(input_data, (bytes, bytearray)):
                    payload_str = input_data.decode("utf-8")
                else:
                    # numpy scalar -> convert properly (avoid "b'...'" form)
                    payload_str = input_data.item()
                    if isinstance(payload_str, (bytes, bytearray)):
                        payload_str = payload_str.decode("utf-8")

                payload = json.loads(payload_str)

                print(f"[REQUEST] Payload keys: {list(payload.keys())}")

                # Validate payload
                is_valid, error_msg = validate_request_payload(payload)
                if not is_valid:
                    print(f"[ERROR] Invalid request: {error_msg}")
                    response_dict = build_error_response(error_msg, "validation_error")
                    response_json = json.dumps(response_dict)

                    # ✅ FIX: output tensor must be numpy array
                    output_tensor = pb_utils.Tensor(
                        "OUTPUT",
                        np.array([response_json], dtype=np.object_)
                    )
                    responses.append(pb_utils.InferenceResponse([output_tensor]))
                    continue

                # Extract request data
                input_id = payload["input_id"]
                params = payload["params"]

                print(f"\n[REQUEST] Processing ID: {input_id}")
                print(f"[REQUEST] Params: {params}")

                # Save uploaded files to temp directory
                temp_dir = TEMP_UPLOAD_DIR / f"request_{input_id}"
                files_dict = save_uploaded_files(payload, temp_dir)

                print(f"[REQUEST] Files saved to: {temp_dir}")

                try:
                    # Generate sketches
                    outputs = generate_sketch_from_assets(
                        input_id=input_id,
                        files_dict=files_dict,
                        params=params,
                        scenes_dir=SCENES_DIR,
                        crops_config=CROPS_CONFIG_PATH,
                        output_dir=OUTPUT_DIR
                    )

                    # Build success response
                    response_dict = build_success_response(
                        sketch_path=outputs["sketch"],
                        cutout_path=outputs["cutout"],
                        face_sketch_path=outputs.get("face_sketch"),
                        scene_paths=outputs.get("scenes", [])
                    )

                    print(f"[REQUEST] ✓ Generation successful for {input_id}")

                except Exception as e:
                    print(f"[ERROR] Generation failed for {input_id}: {e}")
                    traceback.print_exc()
                    response_dict = build_error_response(str(e), "generation_error")

                finally:
                    # Cleanup temp files
                    cleanup_temp_files(temp_dir)
                    print(f"[REQUEST] Cleaned up temp files")

                # Manage cache (keep only most recent N outputs)
                manage_cache(OUTPUT_DIR, max_items=CACHE_MAX_ITEMS)

                # Convert response to JSON string
                response_json = json.dumps(response_dict)

                # ✅ FIX: Create output tensor using numpy array
                output_tensor = pb_utils.Tensor(
                    "OUTPUT",
                    np.array([response_json], dtype=np.object_)
                )

                # Create inference response
                inference_response = pb_utils.InferenceResponse([output_tensor])
                responses.append(inference_response)

            except Exception as e:
                print(f"[ERROR] Request processing failed: {e}")
                traceback.print_exc()

                # Build error response
                error_response = build_error_response(
                    f"Internal server error: {str(e)}",
                    "internal_error"
                )
                response_json = json.dumps(error_response)

                # ✅ FIX: output tensor must be numpy array
                output_tensor = pb_utils.Tensor(
                    "OUTPUT",
                    np.array([response_json], dtype=np.object_)
                )

                responses.append(pb_utils.InferenceResponse([output_tensor]))

        return responses

    def finalize(self):
        """
        Cleanup on model unload
        """
        print("\n[FINALIZE] Shutting down Sketch Generator model...")

        # Clear pipeline cache
        try:
            from core.pipeline_manager import clear_pipeline_cache
            clear_pipeline_cache()
            print("[FINALIZE] Pipeline cache cleared")
        except Exception as e:
            print(f"[FINALIZE] Error clearing cache: {e}")

        print("[FINALIZE] Sketch Generator model unloaded\n")

