"""
Cache Cleanup Script
Maintains output cache by keeping only the most recent N person directories
Can be run manually or as a cron job
"""

import sys
import shutil
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.server_config import OUTPUT_DIR, CACHE_MAX_ITEMS
from utils.file_manager import get_directory_size


def cleanup_cache(output_dir: Path = OUTPUT_DIR, max_items: int = CACHE_MAX_ITEMS, dry_run: bool = False):
    """
    Clean up old cached outputs
    
    Args:
        output_dir: Base output directory
        max_items: Maximum number of person folders to keep
        dry_run: If True, only print what would be deleted
    """
    if not output_dir.exists():
        print(f"[INFO] Output directory does not exist: {output_dir}")
        return
    
    # Get all person directories
    person_dirs = [d for d in output_dir.iterdir() if d.is_dir()]
    
    if len(person_dirs) <= max_items:
        print(f"[INFO] Cache size OK: {len(person_dirs)}/{max_items} items")
        return
    
    # Sort by modification time (oldest first)
    person_dirs.sort(key=lambda d: d.stat().st_mtime)
    
    # Calculate what to delete
    num_to_delete = len(person_dirs) - max_items
    to_delete = person_dirs[:num_to_delete]
    
    print(f"\n{'='*60}")
    print(f"CACHE CLEANUP - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")
    print(f"Total items: {len(person_dirs)}")
    print(f"Max allowed: {max_items}")
    print(f"Items to delete: {num_to_delete}")
    print(f"{'='*60}\n")
    
    total_freed = 0
    
    for i, old_dir in enumerate(to_delete, 1):
        dir_size = get_directory_size(old_dir)
        modified_time = datetime.fromtimestamp(old_dir.stat().st_mtime)
        
        print(f"[{i}/{num_to_delete}] {old_dir.name}")
        print(f"  Last modified: {modified_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Size: {dir_size / (1024*1024):.2f} MB")
        
        if dry_run:
            print(f"  [DRY RUN] Would delete")
        else:
            try:
                shutil.rmtree(old_dir)
                print(f"  ✓ Deleted")
                total_freed += dir_size
            except Exception as e:
                print(f"  ✗ Error: {e}")
        print()
    
    print(f"{'='*60}")
    if dry_run:
        print(f"DRY RUN COMPLETE - No files deleted")
        print(f"Would free: {total_freed / (1024*1024):.2f} MB")
    else:
        print(f"CLEANUP COMPLETE")
        print(f"Space freed: {total_freed / (1024*1024):.2f} MB")
    print(f"{'='*60}\n")


def get_cache_stats(output_dir: Path = OUTPUT_DIR):
    """Print current cache statistics"""
    if not output_dir.exists():
        print(f"[INFO] Output directory does not exist: {output_dir}")
        return
    
    person_dirs = [d for d in output_dir.iterdir() if d.is_dir()]
    
    if not person_dirs:
        print(f"[INFO] Cache is empty")
        return
    
    # Sort by modification time (newest first)
    person_dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    
    total_size = sum(get_directory_size(d) for d in person_dirs)
    
    print(f"\n{'='*60}")
    print(f"CACHE STATISTICS")
    print(f"{'='*60}")
    print(f"Total items: {len(person_dirs)}")
    print(f"Total size: {total_size / (1024*1024):.2f} MB")
    print(f"Max allowed: {CACHE_MAX_ITEMS}")
    print(f"{'='*60}\n")
    
    print(f"{'ID':<15} {'Modified':<20} {'Size (MB)':<10}")
    print(f"{'-'*15} {'-'*20} {'-'*10}")
    
    for d in person_dirs:
        dir_size = get_directory_size(d)
        modified_time = datetime.fromtimestamp(d.stat().st_mtime)
        print(f"{d.name:<15} {modified_time.strftime('%Y-%m-%d %H:%M:%S'):<20} {dir_size / (1024*1024):>8.2f}")
    
    print()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Cache Cleanup Utility')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be deleted without deleting')
    parser.add_argument('--stats', action='store_true', help='Show cache statistics')
    parser.add_argument('--max-items', type=int, default=CACHE_MAX_ITEMS, help=f'Maximum items to keep (default: {CACHE_MAX_ITEMS})')
    
    args = parser.parse_args()
    
    if args.stats:
        get_cache_stats()
    else:
        cleanup_cache(max_items=args.max_items, dry_run=args.dry_run)