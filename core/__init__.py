"""
Core generation modules for Triton server
"""

from .pipeline_manager import (
    load_pipeline,
    load_ip_adapter,
    get_cached_pipeline
)

from .scene_composer import (
    remove_background,
    compose_single_scene,
    run_scene_composition
)

from .generate_core import (
    generate_sketch_from_assets
)

__all__ = [
    # Pipeline management
    'load_pipeline',
    'load_ip_adapter',
    'get_cached_pipeline',
    
    # Scene composition
    'remove_background',
    'compose_single_scene',
    'run_scene_composition',
    
    # Main generation
    'generate_sketch_from_assets'
]