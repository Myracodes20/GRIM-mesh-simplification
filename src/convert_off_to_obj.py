#!/usr/bin/env python3
"""
convert_off_to_obj.py

Recursively finds all .off files in a given input directory (e.g., data/raw/ModelNet40)
and saves them as .obj files in an output directory (e.g., data/raw_obj), mirroring
the original folder structure.
"""

import os
import sys
from pathlib import Path
import trimesh

def convert_off_to_obj(input_root, output_root, verbose=True):
    """
    Convert all .off files under input_root to .obj files under output_root,
    preserving relative paths.
    """
    input_root = Path("data/raw/ModelNet40").resolve()
    output_root = Path("data/raw_obj").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    # Walk through all files
    for root, dirs, files in os.walk(input_root):
        for file in files:
            if file.lower().endswith('.off'):
                off_path = Path(root) / file
                # Determine relative path from input_root
                rel_path = off_path.relative_to(input_root)
                # Replace extension with .obj
                obj_rel = rel_path.with_suffix('.obj')
                obj_path = output_root / obj_rel

                # Ensure output subdirectory exists
                obj_path.parent.mkdir(parents=True, exist_ok=True)

                if verbose:
                    print(f"Converting: {off_path} -> {obj_path}")

                try:
                    mesh = trimesh.load(off_path, force='mesh')
                    # Export as OBJ
                    mesh.export(obj_path, file_type='obj')
                except Exception as e:
                    print(f"Error processing {off_path}: {e}", file=sys.stderr)

    if verbose:
        print("Conversion completed.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Convert .off files to .obj preserving folder structure.")
    parser.add_argument('--input', '-i', default='data/raw/ModelNet40',
                        help='Root directory containing .off files (default: data/raw/ModelNet40)')
    parser.add_argument('--output', '-o', default='data/raw_obj',
                        help='Output directory for .obj files (default: data/raw_obj)')
    args = parser.parse_args()

    convert_off_to_obj(args.input, args.output)