"""
File Management Utilities
Handles temporary file storage, cleanup, and cache management
"""

import shutil
import json
import base64
import numpy as np
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime


def save_uploaded_files(request_data: Dict, temp_dir: Path) -> Dict[str, Path]:
    """
    Decode and save uploaded files from Triton request to temporary directory
    
    Args:
        request_data: Dict containing 'files' with base64-encoded data
        temp_dir: Temporary directory to save files
    
    Returns:
        Dict mapping file keys to saved paths
    """
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    saved_files = {}
    files_data = request_data.get('files', {})
    
    for filename, base64_data in files_data.items():
        file_path = temp_dir / filename
        
        # Decode and save based on file type
        if filename.endswith('.json'):
            # JSON files: decode as text
            json_str = base64.b64decode(base64_data).decode('utf-8')
            with open(file_path, 'w') as f:
                f.write(json_str)
        
        elif filename.endswith('.npy'):
            # NumPy arrays: decode and save
            npy_bytes = base64.b64decode(base64_data)
            with open(file_path, 'wb') as f:
                f.write(npy_bytes)
        
        else:
            # Images (jpg, png): decode binary
            img_bytes = base64.b64decode(base64_data)
            with open(file_path, 'wb') as f:
                f.write(img_bytes)
        
        saved_files[filename] = file_path
    
    return saved_files


def cleanup_temp_files(temp_dir: Path):
    """
    Remove temporary directory and all its contents
    
    Args:
        temp_dir: Directory to remove
    """
    if temp_dir.exists():
        try:
            shutil.rmtree(temp_dir)
        except Exception as e:
            print(f"[WARN] Failed to cleanup temp dir {temp_dir}: {e}")


def manage_cache(output_dir: Path, max_items: int = 5):
    """
    Maintain cache by keeping only the most recent N person IDs
    Deletes oldest directories if cache exceeds max_items
    
    Args:
        output_dir: Base output directory containing person folders
        max_items: Maximum number of person folders to keep
    """
    if not output_dir.exists():
        return
    
    # Get all person directories (subdirectories only)
    person_dirs = [d for d in output_dir.iterdir() if d.is_dir()]
    
    if len(person_dirs) <= max_items:
        return
    
    # Sort by modification time (oldest first)
    person_dirs.sort(key=lambda d: d.stat().st_mtime)
    
    # Delete oldest directories
    num_to_delete = len(person_dirs) - max_items
    for i in range(num_to_delete):
        old_dir = person_dirs[i]
        try:
            shutil.rmtree(old_dir)
            print(f"[CACHE] Deleted old cache: {old_dir.name}")
        except Exception as e:
            print(f"[WARN] Failed to delete cache {old_dir.name}: {e}")


def get_directory_size(directory: Path) -> int:
    """
    Calculate total size of directory in bytes
    
    Args:
        directory: Directory path
    
    Returns:
        Total size in bytes
    """
    total_size = 0
    for item in directory.rglob('*'):
        if item.is_file():
            total_size += item.stat().st_size
    return total_size


def create_request_metadata(input_id: str, params: Dict) -> Dict:
    """
    Create metadata for tracking request
    
    Args:
        input_id: Person ID
        params: Generation parameters
    
    Returns:
        Metadata dict
    """
    return {
        'input_id': input_id,
        'timestamp': datetime.now().isoformat(),
        'params': params,
        'status': 'processing'
    }