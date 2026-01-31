"""
Standalone Test Script for Triton Server
Tests generation without client by simulating a request
"""

import sys
import json
import base64
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.generate_core import generate_sketch_from_assets
from utils.file_manager import save_uploaded_files, cleanup_temp_files
from utils.response_builder import build_success_response, build_error_response
from config.server_config import (
    TEMP_UPLOAD_DIR,
    OUTPUT_DIR,
    SCENES_DIR,
    CROPS_CONFIG_PATH
)


def create_test_payload(preprocessed_dir: Path, input_id: str) -> dict:
    """
    Create a test payload by encoding files from a preprocessed directory
    
    Args:
        preprocessed_dir: Path to preprocessed_data/{input_id}/
        input_id: Person ID
    
    Returns:
        Dict matching client payload format
    """
    print(f"[TEST] Creating payload from: {preprocessed_dir}")
    
    if not preprocessed_dir.exists():
        raise FileNotFoundError(f"Preprocessed directory not found: {preprocessed_dir}")
    
    payload = {
        "input_id": input_id,
        "params": {
            "use_lora": True,
            "faceid_strength": 0.85,
            "use_lcm": True
        },
        "files": {}
    }
    
    # Required files
    required_files = [
        "enhanced.jpg",
        "body_edges.png",
        "metadata.json"
    ]
    
    # Optional files
    optional_files = [
        "face_cropped.jpg",
        "face_edges.png",
        "face_embedding.npy"
    ]
    
    # Encode required files
    for filename in required_files:
        file_path = preprocessed_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Required file not found: {file_path}")
        
        with open(file_path, 'rb') as f:
            payload["files"][filename] = base64.b64encode(f.read()).decode('utf-8')
        
        print(f"  ✓ Encoded: {filename}")
    
    # Encode optional files
    for filename in optional_files:
        file_path = preprocessed_dir / filename
        if file_path.exists():
            with open(file_path, 'rb') as f:
                payload["files"][filename] = base64.b64encode(f.read()).decode('utf-8')
            print(f"  ✓ Encoded: {filename}")
    
    print(f"[TEST] Payload created with {len(payload['files'])} files")
    return payload


def test_generation(preprocessed_dir: Path, input_id: str):
    """
    Test generation pipeline standalone
    
    Args:
        preprocessed_dir: Path to preprocessed_data/{input_id}/
        input_id: Person ID
    """
    print("\n" + "="*80)
    print("TRITON SERVER TEST - STANDALONE GENERATION".center(80))
    print("="*80 + "\n")
    
    try:
        # Create test payload
        payload = create_test_payload(preprocessed_dir, input_id)
        
        # Save files to temp directory
        temp_dir = TEMP_UPLOAD_DIR / f"test_{input_id}"
        print(f"\n[TEST] Saving files to temp: {temp_dir}")
        files_dict = save_uploaded_files(payload, temp_dir)
        
        # Run generation
        print(f"\n[TEST] Starting generation...")
        print(f"  Input ID: {input_id}")
        print(f"  Params: {payload['params']}")
        
        outputs = generate_sketch_from_assets(
            input_id=input_id,
            files_dict=files_dict,
            params=payload['params'],
            scenes_dir=SCENES_DIR,
            crops_config=CROPS_CONFIG_PATH,
            output_dir=OUTPUT_DIR
        )
        
        # Build response
        response = build_success_response(
            sketch_path=outputs['sketch'],
            cutout_path=outputs['cutout'],
            face_sketch_path=outputs.get('face_sketch'),
            scene_paths=outputs.get('scenes', [])
        )
        
        # Cleanup temp files
        cleanup_temp_files(temp_dir)
        
        # Print results
        print("\n" + "="*80)
        print("TEST RESULTS".center(80))
        print("="*80)
        print(f"Status: {response['status']}")
        print(f"\nGenerated Outputs:")
        print(f"  Main Sketch: {outputs['sketch']}")
        print(f"  Cutout: {outputs['cutout']}")
        
        if outputs.get('face_sketch'):
            print(f"  Face Sketch: {outputs['face_sketch']}")
        
        if outputs.get('scenes'):
            print(f"  Scenes: {len(outputs['scenes'])} composed")
            for scene_path in outputs['scenes']:
                print(f"    - {scene_path.name}")
        
        print("\n" + "="*80)
        print("✓ TEST PASSED".center(80))
        print("="*80 + "\n")
        
        return True
        
    except Exception as e:
        print("\n" + "="*80)
        print("✗ TEST FAILED".center(80))
        print("="*80)
        print(f"Error: {e}")
        
        import traceback
        traceback.print_exc()
        
        print("="*80 + "\n")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test Triton Server Generation')
    parser.add_argument('preprocessed_dir', type=Path, help='Path to preprocessed_data/{input_id}/')
    parser.add_argument('--input-id', default=None, help='Input ID (default: use directory name)')
    
    args = parser.parse_args()
    
    # Auto-detect input_id from directory name
    input_id = args.input_id if args.input_id else args.preprocessed_dir.name
    
    success = test_generation(args.preprocessed_dir, input_id)
    sys.exit(0 if success else 1)