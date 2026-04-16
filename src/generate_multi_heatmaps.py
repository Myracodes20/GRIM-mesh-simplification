"""
generate_multi_heatmaps.py - Generate heatmaps and comparison images for multiple meshes.
Usage: python generate_multi_heatmaps.py --categories chair airplane table --max_meshes 5
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Add src to path for imports
sys.path.append(str(Path(__file__).parent))
from hybrid_simplify import hybrid_simplify, load_model, mesh_to_graph
from custom_qem_fixed import CustomQEMSimplifier

# ------------------------------------------------------------
# Helper: relative Hausdorff (not needed for images, but used if we recompute)
# ------------------------------------------------------------
def bounding_box_diagonal(mesh):
    bbox = mesh.bounds
    return np.linalg.norm(bbox[1] - bbox[0])

def hausdorff_distance(mesh_a, mesh_b, sample_points=5000):
    from scipy.spatial import cKDTree
    points_a = mesh_a.sample(sample_points)
    points_b = mesh_b.sample(sample_points)
    tree_b = cKDTree(points_b)
    dist_a, _ = tree_b.query(points_a)
    tree_a = cKDTree(points_a)
    dist_b, _ = tree_a.query(points_b)
    return max(dist_a.max(), dist_b.max())

# ------------------------------------------------------------
# Heatmap generation (same as earlier but saves to output_dir)
# ------------------------------------------------------------
def create_heatmap(mesh_path, importance_path, output_png, elevation=25, azimuth=45):
    mesh = trimesh.load(mesh_path, force='mesh')
    importance = np.load(importance_path)
    imp_norm = (importance - importance.min()) / (importance.max() - importance.min() + 1e-8)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=elevation, azim=azimuth)
    verts = mesh.vertices
    faces = mesh.faces
    cmap = plt.cm.RdYlBu_r
    colors = cmap(imp_norm)
    face_colors = colors[faces].mean(axis=1)
    mesh_collection = Poly3DCollection(verts[faces], alpha=0.9, linewidths=0, facecolors=face_colors)
    ax.add_collection3d(mesh_collection)
    ax.set_xlim(verts[:,0].min(), verts[:,0].max())
    ax.set_ylim(verts[:,1].min(), verts[:,1].max())
    ax.set_zlim(verts[:,2].min(), verts[:,2].max())
    ax.set_title(f"Importance Heatmap: {Path(mesh_path).stem}\n(Red = High, Blue = Low)", fontsize=10)
    ax.set_axis_off()
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array(importance)
    cbar = plt.colorbar(sm, ax=ax, shrink=0.5, aspect=20)
    cbar.set_label("Importance Score", fontsize=8)
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved heatmap: {output_png}")

# ------------------------------------------------------------
# Side‑by‑side comparison (original, pure QEM, hybrid)
# ------------------------------------------------------------
def create_comparison(original_path, qem_path, hybrid_path, output_png, elevation=25, azimuth=45):
    orig = trimesh.load(original_path, force='mesh')
    qem = trimesh.load(qem_path, force='mesh')
    hybrid = trimesh.load(hybrid_path, force='mesh')
    fig = plt.figure(figsize=(15, 5))
    titles = [
        f"Original\n{len(orig.vertices)} v, {len(orig.faces)} f",
        f"Pure QEM (β=0)\n{len(qem.vertices)} v, {len(qem.faces)} f",
        f"Hybrid (β=1.0)\n{len(hybrid.vertices)} v, {len(hybrid.faces)} f"
    ]
    meshes = [orig, qem, hybrid]
    for i, (mesh, title) in enumerate(zip(meshes, titles)):
        ax = fig.add_subplot(1, 3, i+1, projection='3d')
        ax.view_init(elev=elevation, azim=azimuth)
        verts = mesh.vertices
        faces = mesh.faces
        ax.plot_trisurf(verts[:,0], verts[:,1], verts[:,2], triangles=faces, shade=True, alpha=0.9, color='lightblue')
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved comparison: {output_png}")

# ------------------------------------------------------------
# Ensure simplified meshes exist (generate if missing)
# ------------------------------------------------------------
def ensure_simplified_mesh(mesh_path, category, beta, output_path, device='cpu'):
    """Run hybrid_simplify.py if output_path does not exist."""
    if Path(output_path).exists():
        return
    print(f"  Generating {output_path} (β={beta})...")
    cmd = [
        sys.executable, "hybrid_simplify.py",
        "--mesh", str(mesh_path),
        "--category", category,
        "--beta", str(beta),
        "--output", str(output_path),
        "--device", device
    ]
    subprocess.run(cmd, check=True)

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--categories', nargs='+', default=['chair', 'airplane', 'table'])
    parser.add_argument('--max_meshes', type=int, default=5, help='Number of meshes per category')
    parser.add_argument('--output_dir', type=str, default='output', help='Directory to save images')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    output_dir = Path(__file__).parent / args.output_dir
    output_dir.mkdir(exist_ok=True)

    data_root = Path("../data/processed/ModelNet40")
    for cat in args.categories:
        test_dir = data_root / cat / "test"
        if not test_dir.exists():
            print(f"Category {cat} test directory not found, skipping.")
            continue
        obj_files = sorted(test_dir.glob("*.obj"))[:args.max_meshes]
        print(f"\nProcessing {len(obj_files)} meshes for {cat}...")
        for obj_path in obj_files:
            name = obj_path.stem
            print(f"\n{name}:")
            # 1. Heatmap (needs .imp.npy)
            imp_path = obj_path.with_suffix('.imp.npy')
            if not imp_path.exists():
                print(f"  Warning: {imp_path} not found, skipping heatmap.")
            else:
                heatmap_png = output_dir / f"{cat}_{name}_heatmap.png"
                create_heatmap(obj_path, imp_path, heatmap_png)

            # 2. Pure QEM and hybrid simplified meshes
            pure_qem_path = output_dir / f"pure_qem_{name}.obj"
            hybrid_path = output_dir / f"hybrid_{name}.obj"
            ensure_simplified_mesh(obj_path, cat, 0.0, pure_qem_path, args.device)
            ensure_simplified_mesh(obj_path, cat, 1.0, hybrid_path, args.device)

            # 3. Comparison image
            comparison_png = output_dir / f"{cat}_{name}_comparison.png"
            create_comparison(obj_path, pure_qem_path, hybrid_path, comparison_png)

    print("\nAll images saved in:", output_dir)

if __name__ == "__main__":
    main()