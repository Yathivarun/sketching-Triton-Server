"""
Image Processing Utilities
Helper functions for image manipulation and encoding
"""

import base64
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple
from io import BytesIO


def blend_face_sketch(
    fullbody_sketch: Image.Image,
    face_sketch: Image.Image,
    face_crop_box: Tuple[int, int, int, int],
    blend_margin: int = 20
) -> Image.Image:
    """
    Blend face sketch into body sketch with smooth margins
    
    Args:
        fullbody_sketch: Full body sketch image
        face_sketch: Face-only sketch image
        face_crop_box: (x1, y1, x2, y2) coordinates where face was cropped
        blend_margin: Pixels to feather at edges
    
    Returns:
        Blended image
    """
    crop_x1, crop_y1, crop_x2, crop_y2 = face_crop_box
    
    # Resize face sketch to match crop box size
    face_sketch_resized = face_sketch.resize(
        (crop_x2 - crop_x1, crop_y2 - crop_y1),
        Image.LANCZOS
    )
    
    result = fullbody_sketch.copy()
    
    # Create feathered mask
    mask = Image.new('L', face_sketch_resized.size, 255)
    
    if blend_margin > 0:
        mask_array = np.array(mask).astype(float)
        h, w = mask_array.shape
        
        for i in range(blend_margin):
            alpha = i / blend_margin
            
            # Top edge
            if i < h:
                mask_array[i, :] *= alpha
            
            # Bottom edge
            if h - i - 1 >= 0:
                mask_array[h - i - 1, :] *= alpha
            
            # Left edge
            if i < w:
                mask_array[:, i] *= alpha
            
            # Right edge
            if w - i - 1 >= 0:
                mask_array[:, w - i - 1] *= alpha
        
        mask = Image.fromarray(mask_array.astype(np.uint8))
    
    # Paste with mask
    result.paste(face_sketch_resized, (crop_x1, crop_y1), mask)
    
    return result


def apply_gamma_correction(img: Image.Image, gamma: float = 1.3) -> Image.Image:
    """
    Apply gamma correction to brighten/darken image
    
    Args:
        img: Input image
        gamma: Gamma value (>1 brightens, <1 darkens)
    
    Returns:
        Corrected image
    """
    img_array = np.array(img).astype(np.float32) / 255.0
    corrected = np.power(img_array, 1.0 / gamma)
    corrected = (corrected * 255).astype(np.uint8)
    return Image.fromarray(corrected)


def decode_base64_image(base64_str: str) -> Image.Image:
    """
    Decode base64 string to PIL Image
    
    Args:
        base64_str: Base64 encoded image string
    
    Returns:
        PIL Image
    """
    img_bytes = base64.b64decode(base64_str)
    return Image.open(BytesIO(img_bytes))


def encode_image_base64(img_path: Path, format: str = "JPEG", quality: int = 95) -> str:
    """
    Encode image file to base64 string
    
    Args:
        img_path: Path to image file
        format: Image format (JPEG, PNG)
        quality: JPEG quality (1-100)
    
    Returns:
        Base64 encoded string
    """
    img = Image.open(img_path)
    
    # Convert RGBA to RGB for JPEG
    if format.upper() == "JPEG" and img.mode == "RGBA":
        # Create white background
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3] if img.mode == "RGBA" else None)
        img = bg
    
    buffer = BytesIO()
    
    if format.upper() == "JPEG":
        img.save(buffer, format="JPEG", quality=quality)
    elif format.upper() == "PNG":
        img.save(buffer, format="PNG")
    else:
        img.save(buffer, format=format)
    
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode('utf-8')


def save_base64_image(base64_str: str, output_path: Path):
    """
    Decode base64 string and save to file
    
    Args:
        base64_str: Base64 encoded image
        output_path: Where to save the image
    """
    img_bytes = base64.b64decode(base64_str)
    with open(output_path, 'wb') as f:
        f.write(img_bytes)