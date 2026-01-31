"""
Core Generation Logic
Main generation function refactored from generate.py
"""

import torch
import json
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, Optional, Tuple
from diffusers import LCMScheduler

from .pipeline_manager import load_pipeline, load_ip_adapter
from .scene_composer import run_scene_composition
from utils.image_utils import blend_face_sketch


def _build_gender_aware_prompt(base_prompt: str, gender: str, has_beard: bool, use_lcm: bool = False) -> str:
    """Build prompt with gender-specific adjustments"""
    if use_lcm:
        base_prompt = "(manga style sketch), (Anime), (rough pencil sketch:1.3), (graphite texture:1.3), (visible strokes:1.2), hand-drawn portrait, detailed shading, realistic pencil art, (hatching:1.1), monochrome drawing, high contrast"
    
    gender_additions = {
        'male': ", masculine facial features, defined jawline, strong bone structure",
        'female': ", feminine facial features, soft contours, delicate features"
    }
    
    enhanced_prompt = base_prompt
    if gender in gender_additions:
        enhanced_prompt += gender_additions[gender]
    
    if gender == 'male' and has_beard:
        enhanced_prompt += ", full beard, facial hair texture, well-defined beard contours, visible hair strands"
    
    return enhanced_prompt


def _build_gender_aware_negative(base_negative: str, gender: str, use_lcm: bool = False) -> str:
    """Build negative prompt with gender-specific exclusions"""
    if use_lcm:
        base_negative = "color, colored, photorealistic, photo, (smooth:1.2), blur, blurry, low quality, distorted, deformed, ugly, watermark"
    
    if gender == 'male':
        return base_negative + ", feminine features, makeup, lipstick, smooth face without facial hair texture"
    elif gender == 'female':
        return base_negative + ", masculine features, beard, mustache, facial hair"
    return base_negative


def _generate_single_sketch(
    img: Image.Image,
    pipe,
    ip_adapter,
    controlnet_img: Image.Image,
    faceid_embeds: Optional[torch.Tensor],
    faceid_strength: float,
    device: str,
    dtype: torch.dtype,
    seed: int,
    use_lora: bool,
    gender: str = 'unknown',
    has_beard: bool = False,
    use_lcm: bool = True
) -> Image.Image:
    """
    Generate single sketch (body or face)
    
    Args:
        img: Source image (not used, kept for compatibility)
        pipe: Loaded pipeline
        ip_adapter: IP-Adapter instance or None
        controlnet_img: Edge map for ControlNet
        faceid_embeds: Face embedding tensor or None
        faceid_strength: IP-Adapter strength
        device: Device to run on
        dtype: Data type
        seed: Random seed
        use_lora: Whether LoRA is loaded
        gender: 'male', 'female', or 'unknown'
        has_beard: Whether subject has beard
        use_lcm: Whether using LCM scheduler
    
    Returns:
        Generated sketch image
    """
    is_lcm = isinstance(pipe.scheduler, LCMScheduler)
    
    # Build prompts
    if use_lora:
        if is_lcm:
            base_prompt = "(rough pencil sketch:1.3), (graphite texture:1.3), (visible strokes:1.2), hand-drawn portrait, detailed shading, realistic pencil art, (hatching:1.1), monochrome drawing, high contrast"
        else:
            base_prompt = "pencil sketch, graphite drawing, hand-drawn portrait, detailed shading, realistic pencil art, professional sketch, soft shadows, clean lines, artistic portrait, monochrome drawing, traditional art style, high quality pencil work"
    else:
        if is_lcm:
            base_prompt = "(graphite pencil portrait:1.3), smooth shading, bold outlines, clean facial features, 2B graphite texture, (rough sketch style:1.2), white background"
        else:
            base_prompt = "Hand-drawn graphite pencil portrait, smooth shading, bold outlines, clean facial features, dark eyelashes and eyebrows, soft skin shading, 2B graphite texture, slightly stylized realism, no cross-hatching, high contrast highlights, thick pencil strokes around hair and jawline, clear edges, white background"
    
    prompt = _build_gender_aware_prompt(base_prompt, gender, has_beard, use_lcm=is_lcm)
    
    base_negative = "color, colored, photorealistic, photo, blur, blurry, low quality, distorted, disfigured, deformed, ugly face, bad anatomy, watermark, signature, text, expressionless, blank stare, neutral face, noise, grainy, artifacts, pixelated, jpeg artifacts, wrong eyes, malformed mouth, bad teeth, extra fingers, over-shaded, too dark, muddy shadows, dirty appearance"
    
    negative = _build_gender_aware_negative(base_negative, gender, use_lcm=is_lcm)
    
    # Device-specific generator
    if device == "mps":
        generator = torch.Generator(device="cpu").manual_seed(seed)
    else:
        generator = torch.Generator(device=device).manual_seed(seed)
    
    # Set inference parameters
    if is_lcm:
        num_inference_steps = 4
        guidance_scale = 2.5
        controlnet_scale = 0.95
    else:
        num_inference_steps = 20
        guidance_scale = 7.0
        controlnet_scale = 0.9
    
    # Try IP-Adapter if available
    if ip_adapter and faceid_embeds is not None:
        faceid_embeds = faceid_embeds.to(device=device, dtype=dtype)
        try:
            images = ip_adapter.generate(
                faceid_embeds=faceid_embeds,
                prompt=prompt,
                negative_prompt=negative,
                num_samples=1,
                seed=seed,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                scale=faceid_strength,
                image=controlnet_img,
                controlnet_conditioning_scale=controlnet_scale,
                width=controlnet_img.width,
                height=controlnet_img.height
            )
            return images[0]
        except Exception as e:
            print(f"[WARN] IP-Adapter generation failed, falling back: {e}")
    
    # Fallback to standard pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            negative_prompt=negative,
            image=controlnet_img,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            controlnet_conditioning_scale=controlnet_scale,
            generator=generator,
            width=controlnet_img.width,
            height=controlnet_img.height
        )
    return result.images[0]


def generate_sketch_from_assets(
    input_id: str,
    files_dict: Dict[str, Path],
    params: Dict,
    scenes_dir: Path,
    crops_config: Path,
    output_dir: Path
) -> Dict[str, Path]:
    """
    Main generation function - called by Triton backend
    
    Args:
        input_id: Person ID
        files_dict: Dictionary mapping filenames to temp file paths
            Required: 'enhanced.jpg', 'body_edges.png', 'metadata.json'
            Optional: 'face_cropped.jpg', 'face_edges.png', 'face_embedding.npy'
        params: Generation parameters
            - use_lora: bool
            - faceid_strength: float
            - use_lcm: bool
        scenes_dir: Path to scenes directory
        crops_config: Path to crops.json
        output_dir: Directory to save outputs
    
    Returns:
        Dict containing paths to all generated outputs:
        {
            'sketch': Path,
            'cutout': Path,
            'face_sketch': Path or None,
            'scenes': [Path, Path, ...]
        }
    """
    print(f"\n[GENERATE] Starting generation for ID: {input_id}")
    
    # Create output directory
    person_output_dir = output_dir / input_id
    person_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    metadata_path = files_dict['metadata.json']
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Extract metadata
    orig_size = tuple(metadata['original_size'])
    gender = metadata['gender']
    has_beard = metadata['has_beard']
    primary_face = metadata['primary_face']
    face_crop_box = metadata.get('face_crop_box')
    has_face_embedding = metadata['has_face_embedding']
    
    print(f"  Gender: {gender}, Beard: {has_beard}, Face: {primary_face}")
    
    # Load images
    enhanced = Image.open(files_dict['enhanced.jpg'])
    body_edges = Image.open(files_dict['body_edges.png'])
    
    face_img = None
    face_edges = None
    if 'face_cropped.jpg' in files_dict and 'face_edges.png' in files_dict:
        face_img = Image.open(files_dict['face_cropped.jpg'])
        face_edges = Image.open(files_dict['face_edges.png'])
    
    # Load face embedding
    faceid_embeds = None
    if has_face_embedding and 'face_embedding.npy' in files_dict:
        embedding_np = np.load(files_dict['face_embedding.npy'])
        faceid_embeds = torch.from_numpy(embedding_np).unsqueeze(0)
    
    # Load pipeline
    print("[GENERATE] Loading pipeline...")
    pipe, lora_loaded = load_pipeline(
        load_lora=params['use_lora'],
        use_lcm=params['use_lcm']
    )
    
    # Get device and dtype from pipeline
    device = str(pipe.device)
    dtype = pipe.dtype
    
    # Load IP-Adapter
    ip_adapter = None
    if faceid_embeds is not None:
        ip_adapter = load_ip_adapter(pipe, device, dtype)
    
    # Generate body sketch
    print("[GENERATE] Generating body sketch...")
    body_sketch = _generate_single_sketch(
        enhanced, pipe, ip_adapter, body_edges,
        faceid_embeds, params['faceid_strength'],
        device, dtype, seed=1234, use_lora=lora_loaded,
        gender=gender, has_beard=has_beard, use_lcm=params['use_lcm']
    )
    
    # Resize to original size
    body_sketch = body_sketch.resize(orig_size, Image.LANCZOS)
    print("  ✓ Body sketch generated")
    
    final_sketch = body_sketch
    face_sketch_path = None
    
    # Generate face sketch if available
    if primary_face and face_img is not None and face_edges is not None:
        print("[GENERATE] Generating face sketch...")
        face_sketch = _generate_single_sketch(
            face_img, pipe, ip_adapter, face_edges,
            faceid_embeds, params['faceid_strength'],
            device, dtype, seed=5678, use_lora=lora_loaded,
            gender=gender, has_beard=has_beard, use_lcm=params['use_lcm']
        )
        
        # Save face sketch
        face_sketch_path = person_output_dir / f"{input_id}_face_sketch.jpg"
        face_sketch.save(face_sketch_path, quality=95)
        print(f"  ✓ Face sketch saved")
        
        # Blend face into body
        if face_crop_box:
            print("[GENERATE] Blending face and body...")
            final_sketch = blend_face_sketch(
                body_sketch, face_sketch,
                tuple(face_crop_box), blend_margin=30
            )
            print("  ✓ Blending complete")
    
    # Save main sketch
    sketch_path = person_output_dir / f"{input_id}-sketch.jpg"
    final_sketch.save(sketch_path, quality=95)
    print(f"  ✓ Main sketch saved")
    
    # Scene composition
    print("[GENERATE] Starting scene composition...")
    scene_paths = run_scene_composition(
        final_sketch, input_id, person_output_dir,
        scenes_dir=scenes_dir, crops_config_path=crops_config
    )
    
    # Cutout path (created by scene composer)
    cutout_path = person_output_dir / f"{input_id}_cutout.png"
    
    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print(f"[GENERATE] ✓ Generation complete for {input_id}")
    
    return {
        'sketch': sketch_path,
        'cutout': cutout_path,
        'face_sketch': face_sketch_path,
        'scenes': scene_paths
    }