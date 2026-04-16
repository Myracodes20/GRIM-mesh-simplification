#!/usr/bin/env python3

"""
preprocess_meshes.py
Loads .obj files from data/raw_obj/, performs baseline preprocessing:
- Remove duplicate vertices
- Remove degenerate faces (zero area)
- Remove isolated vertices
- Fix inconsistent normals/winding
- Check manifold and watertight status
- Save cleaned meshes to data/processed/
Preserves original folder structure (train/test splits, categories).

"""

import scipy
import json
from pathlib import Path
import trimesh
from manifold3d import Manifold
import numpy as np
from tqdm import tqdm  # optional: pip install tqdm for progress bar


class MeshPreprocessor:

    """Baseline mesh preprocessing with topology preservation."""

    def __init__(self, verbose=True):
        self.verbose = verbose
        self.stats = {}  # Per-mesh statistics

    def process_mesh(self, input_path, output_path):

        """
        Load, clean using exact Booleans (manifold3d), and save a single mesh.
        Returns dictionary of preprocessing statistics.

        """
        try:

            # Load raw mesh

            mesh = trimesh.load(str(input_path), force='mesh')

            if mesh.is_empty:

                raise ValueError("Empty mesh")

            stats = {

                "input_file": str(input_path),
                "original_vertices": len(mesh.vertices),
                "original_faces": len(mesh.faces),

            }

            # ---------------------------------------------------------

            # NEW PIPELINE: Exact Boolean Union via manifold3d
            # ---------------------------------------------------------
            # The Manifold constructor automatically evaluates intersecting
            # geometry, slices it at the intersections, removes internal
            # hidden faces, and welds the outer shell into a single watertight skin.

            try:

                m = Manifold(mesh.vertices, mesh.faces)

                # Extract the pure, welded geometry back out

                clean_mesh_data = m.to_mesh()
                # Update our trimesh object with the new geometry

                mesh = trimesh.Trimesh(

                    vertices=clean_mesh_data.vert_properties,
                    faces=clean_mesh_data.tri_verts,
                    process=False # Don't let trimesh mess with our clean data

                )

            except Exception as e:

                raise ValueError(f"Manifold CSG failed: {e}")

            # ---------------------------------------------------------
            # Compute quality metrics (these should now almost always be True)

            stats["is_manifold"] = mesh.is_manifold

            stats["is_watertight"] = mesh.is_watertight

            stats["has_boundaries"] = len(mesh.faces_boundary) > 0

            # Final counts

            stats["final_vertices"] = len(mesh.vertices)

            stats["final_faces"] = len(mesh.faces)

            # Calculate reduction (or occasionally increase, if intersections required adding vertices)

            stats["vertex_reduction_pct"] = (1 - stats["final_vertices"] / stats["original_vertices"]) * 100
            stats["face_reduction_pct"] = (1 - stats["final_faces"] / stats["original_faces"]) * 100

            # Save cleaned mesh

            output_path.parent.mkdir(parents=True, exist_ok=True)
            mesh.export(str(output_path), file_type='obj')

            return stats


        except Exception as e:

            if self.verbose:
                print(f"  ERROR: {e}")

            return {"input_file": str(input_path), "error": str(e)}


    def print_stats(self, stats):

        """Print preprocessing statistics for a mesh."""

        if "error" in stats:

            print(f"   Failed: {stats['error']}")

            return


        print(f"   Vertices: {stats['original_vertices']} → {stats['final_vertices']} ({stats['vertex_reduction_pct']:.1f}% reduction)")
        print(f"     Faces: {stats['original_faces']} → {stats['final_faces']} ({stats['face_reduction_pct']:.1f}% reduction)")
        print(f"     Manifold: {stats['is_manifold']}, Watertight: {stats['is_watertight']}")

        if not stats['is_watertight']:
            print(f"       Warning: Mesh has boundaries")


def process_directory(input_root, output_root, verbose=True):

    """
    Recursively process all .obj files from input_root to output_root.
    """

    # USE function parameters, NOT hardcoded paths
    input_root = Path(input_root).resolve()
    output_root = Path(output_root).resolve()


    if not input_root.exists():
        print(f"Error: Input directory not found: {input_root}")

        return


    # Find all .obj files

    obj_files = list(input_root.rglob("*.obj"))
    print(f"Found {len(obj_files)} .obj files to process")
    preprocessor = MeshPreprocessor(verbose=verbose)
    all_stats = []
    failed_files = []



    # Process each file

    for obj_path in tqdm(obj_files, desc="Processing meshes"):
        # Determine relative path from input_root
        rel_path = obj_path.relative_to(input_root)
        # Build output path (preserve structure)
        output_path = output_root / rel_path
        # Process
        stats = preprocessor.process_mesh(obj_path, output_path)

        if "error" in stats:

            failed_files.append(str(obj_path))

            if verbose:

                print(f"  Failed: {obj_path.name} - {stats['error']}")

        else:

            all_stats.append(stats)

            if verbose and len(all_stats) % 100 == 0:

                print(f"  Processed {len(all_stats)} meshes...")


    # Summary

    print("\n" + "="*60)

    print("PREPROCESSING SUMMARY")

    print("="*60)

    print(f"Total files found: {len(obj_files)}")

    print(f"Successfully processed: {len(all_stats)}")

    print(f"Failed: {len(failed_files)}")



    if all_stats:

        avg_vertex_red = np.mean([s["vertex_reduction_pct"] for s in all_stats])

        avg_face_red = np.mean([s["face_reduction_pct"] for s in all_stats])

        manifold_count = sum(1 for s in all_stats if s["is_manifold"])

        watertight_count = sum(1 for s in all_stats if s["is_watertight"])



        print(f"\nAverage vertex reduction: {avg_vertex_red:.2f}%")

        print(f"Average face reduction: {avg_face_red:.2f}%")

        print(f"Manifold meshes: {manifold_count}/{len(all_stats)} ({100*manifold_count/len(all_stats):.1f}%)")

        print(f"Watertight meshes: {watertight_count}/{len(all_stats)} ({100*watertight_count/len(all_stats):.1f}%)")



    if failed_files:

        print(f"\nFailed files (first 10):")

        for f in failed_files[:10]:

            print(f"  - {f}")



    # Save stats to JSON

    stats_file = output_root / "preprocessing_stats_2.json"

    with open(stats_file, 'w') as f:

        json.dump(all_stats, f, indent=2)

    print(f"\nDetailed stats saved to: {stats_file}")



    return all_stats, failed_files



if __name__ == "__main__":

    # ============================================================
    # HARDCODED PATHS - CHANGE THESE IF NEEDED
    # ============================================================

    INPUT_DIR = "data/raw_obj/ModelNet40"

    OUTPUT_DIR = "data/processed_again/ModelNet40"

    # ============================================================
    # Just call process_directory directly with hardcoded paths

    process_directory(INPUT_DIR, OUTPUT_DIR, verbose=True) 