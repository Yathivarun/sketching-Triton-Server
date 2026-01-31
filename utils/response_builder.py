"""
Response Builder
Constructs JSON responses for Triton inference requests
"""

from pathlib import Path
from typing import Dict, Optional, List
from .image_utils import encode_image_base64


def build_success_response(
    sketch_path: Path,
    cutout_path: Path,
    face_sketch_path: Optional[Path] = None,
    scene_paths: Optional[List[Path]] = None
) -> Dict:
    """
    Build successful generation response with all outputs as base64
    
    Args:
        sketch_path: Path to main sketch image
        cutout_path: Path to transparent cutout PNG
        face_sketch_path: Optional path to face sketch
        scene_paths: Optional list of scene composition paths
    
    Returns:
        Response dict matching client expectations:
        {
            "status": "success",
            "outputs": {
                "sketch": "base64...",
                "cutout": "base64...",
                "face_sketch": "base64...",  # optional
                "scenes": {
                    "1": "base64...",
                    "2": "base64...",
                    ...
                }
            }
        }
    """
    outputs = {}
    
    # Main sketch (required)
    if sketch_path.exists():
        outputs['sketch'] = encode_image_base64(sketch_path, format="JPEG", quality=95)
    
    # Cutout (required)
    if cutout_path.exists():
        outputs['cutout'] = encode_image_base64(cutout_path, format="PNG")
    
    # Face sketch (optional)
    if face_sketch_path and face_sketch_path.exists():
        outputs['face_sketch'] = encode_image_base64(face_sketch_path, format="JPEG", quality=95)
    
    # Scene compositions (optional)
    if scene_paths:
        scenes = {}
        for scene_path in scene_paths:
            if scene_path.exists():
                # Extract scene number from filename (e.g., "1001_scene_1.jpg" -> "1")
                scene_filename = scene_path.stem  # "1001_scene_1"
                scene_id = scene_filename.split('_')[-1]  # "1"
                scenes[scene_id] = encode_image_base64(scene_path, format="JPEG", quality=95)
        
        if scenes:
            outputs['scenes'] = scenes
    
    return {
        "status": "success",
        "outputs": outputs
    }


def build_error_response(error_message: str, error_type: str = "generation_error") -> Dict:
    """
    Build error response
    
    Args:
        error_message: Human-readable error description
        error_type: Error category (generation_error, validation_error, etc.)
    
    Returns:
        Error response dict:
        {
            "status": "error",
            "error_type": "...",
            "error": "..."
        }
    """
    return {
        "status": "error",
        "error_type": error_type,
        "error": error_message
    }


def validate_request_payload(payload: Dict) -> tuple[bool, Optional[str]]:
    """
    Validate incoming request payload
    
    Args:
        payload: Request data from client
    
    Returns:
        (is_valid, error_message)
    """
    # Check required fields
    if 'input_id' not in payload:
        return False, "Missing required field: input_id"
    
    if 'params' not in payload:
        return False, "Missing required field: params"
    
    if 'files' not in payload:
        return False, "Missing required field: files"
    
    files = payload['files']
    
    # Check required files
    required_files = ['enhanced.jpg', 'body_edges.png', 'metadata.json']
    for req_file in required_files:
        if req_file not in files:
            return False, f"Missing required file: {req_file}"
    
    # Validate params
    params = payload['params']
    required_params = ['use_lora', 'faceid_strength', 'use_lcm']
    for param in required_params:
        if param not in params:
            return False, f"Missing required parameter: {param}"
    
    return True, None