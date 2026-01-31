"""
Scene Composer
Handles background removal and scene composition
"""

import json
from PIL import Image
from pathlib import Path
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed

# Import rembg for background removal
try:
    from rembg import remove, new_session
    REMBG_AVAILABLE = True
except Exception as e:
    REMBG_AVAILABLE = False
    print(f"[WARN] rembg not available - scene composition will be disabled: {e}")

from config.server_config import SCENES_DIR, CROPS_CONFIG_PATH

# Global rembg session (safe initialization)
if REMBG_AVAILABLE:
    try:
        _REMBG_SESSION = new_session(
            "u2net",
            providers=["CPUExecutionProvider"]
        )
        print("[INFO] RemBG session initialized (CPU)")
    except Exception as e:
        print(f"[WARN] RemBG init failed: {e}")
        _REMBG_SESSION = None
else:
    _REMBG_SESSION = None



def _init_rembg():
    """Initialize rembg session (lazy loading)"""
    global _REMBG_SESSION
    if _REMBG_SESSION is None and REMBG_AVAILABLE:
        print("[INFO] Initializing RemBG session...")
        try:
            _REMBG_SESSION = new_session("u2net")
        except:
            _REMBG_SESSION = new_session("u2netp")


def remove_background(img: Image.Image) -> Image.Image:
    """
    Remove white background from sketch to create transparent cutout
    
    Args:
        img: Input sketch image
    
    Returns:
        RGBA image with transparent background
    """
    if not REMBG_AVAILABLE:
        print("[WARN] RemBG not available, returning original image")
        return img.convert("RGBA")
    
    _init_rembg()
    
    # Ensure RGB mode
    if img.mode != 'RGBA':
        img = img.convert('RGB')
    
    # Remove background
    result = remove(img, session=_REMBG_SESSION)
    return result


def compose_single_scene(
    sketch_rgba: Image.Image,
    scene_path: Path,
    bbox: List[int],
    blend_margin: int = 20
) -> Image.Image:
    """
    Place transparent sketch into scene at specified bounding box
    
    Args:
        sketch_rgba: Transparent sketch (RGBA)
        scene_path: Path to scene background image
        bbox: [x1, y1, x2, y2] placement coordinates
        blend_margin: Feather pixels at edges (unused for now)
    
    Returns:
        Composed scene image (RGB)
    """
    # Load scene
    scene = Image.open(scene_path).convert("RGB")
    
    x1, y1, x2, y2 = bbox
    target_w = x2 - x1
    target_h = y2 - y1
    
    # Scale sketch to FILL the bounding box
    sketch_w, sketch_h = sketch_rgba.size
    ratio = max(target_w / sketch_w, target_h / sketch_h)
    new_w = int(sketch_w * ratio)
    new_h = int(sketch_h * ratio)
    
    resized_sketch = sketch_rgba.resize((new_w, new_h), Image.LANCZOS)
    
    # Center within bounding box
    offset_x = x1 + (target_w - new_w) // 2
    offset_y = y1 + (target_h - new_h) // 2
    
    # Create canvas and paste
    final_scene = scene.copy().convert("RGBA")
    final_scene.paste(resized_sketch, (offset_x, offset_y), resized_sketch)
    
    return final_scene.convert("RGB")


def run_scene_composition(
    final_sketch: Image.Image,
    output_id: str,
    output_dir: Path,
    scenes_dir: Path = SCENES_DIR,
    crops_config_path: Path = CROPS_CONFIG_PATH
) -> List[Path]:
    """
    Generate all scene compositions in parallel
    
    Args:
        final_sketch: Final blended sketch
        output_id: Person ID
        output_dir: Directory to save outputs
        scenes_dir: Directory containing scene backgrounds
        crops_config_path: Path to crops.json
    
    Returns:
        List of paths to generated scene images
    """
    if not REMBG_AVAILABLE:
        print("[WARN] RemBG not available, skipping scene composition")
        return []
    
    if not scenes_dir.exists():
        print(f"[INFO] No scenes directory found at {scenes_dir}")
        return []
    
    # Load crops config
    crops_data = {}
    if crops_config_path.exists():
        with open(crops_config_path, 'r') as f:
            crops_data = json.load(f)
    else:
        print(f"[WARN] Crops config not found: {crops_config_path}")
        return []
    
    print(f"\n[INFO] Starting Scene Composition...")
    
    # 1. Remove background to create cutout
    print("  > Removing background from sketch...")
    sketch_transparent = remove_background(final_sketch)
    
    # Save cutout
    cutout_filename = f"{output_id}_cutout.png"
    cutout_path = output_dir / cutout_filename
    sketch_transparent.save(cutout_path)
    print(f"  ✓ Saved Cutout: {cutout_filename}")
    
    generated_scenes = []
    
    # 2. Gather scene files
    scene_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        scene_files.extend(list(scenes_dir.glob(ext)))
    
    if not scene_files:
        print("[INFO] No scene files found")
        return []
    
    # 3. Parallel processing
    def process_scene(scene_file):
        scene_id = scene_file.stem
        if scene_id in crops_data:
            try:
                # Use first slot (index 0)
                bbox = crops_data[scene_id][0]
                composed_img = compose_single_scene(sketch_transparent, scene_file, bbox)
                
                output_filename = f"{output_id}_scene_{scene_id}.jpg"
                save_path = output_dir / output_filename
                
                composed_img.save(save_path, quality=95)
                return save_path
            except Exception as e:
                print(f"    ✗ Failed to compose scene {scene_id}: {e}")
                return None
        return None
    
    # Execute in parallel
    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_scene, sf) for sf in scene_files]
        
        for future in as_completed(futures):
            result = future.result()
            if result:
                generated_scenes.append(result)
                print(f"    ✓ Scene composed: {result.name}")
    
    return generated_scenes
