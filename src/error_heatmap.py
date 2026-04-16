"""
error_heatmap.py - Generate Metro‑style error heatmap (blue=low error, red=high error).
Usage: python error_heatmap.py --original <path> --simplified <path> --category <name> --output_dir <dir>
"""

import argparse
from pathlib import Path
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import cKDTree

def per_vertex_error(original_mesh, simplified_mesh):
    """For each vertex in simplified mesh, distance to nearest point on original mesh."""
    points_orig = original_mesh.vertices
    points_simp = simplified_mesh.vertices
    tree = cKDTree(points_orig)
    distances, _ = tree.query(points_simp)
    return distances

def create_error_heatmap(original_path, simplified_path, output_png, title,
                         elevation=25, azimuth=45, cmap='RdYlBu_r'):
    """Generate a heatmap on the simplified mesh: blue=low error, red=high error."""
    orig = trimesh.load(original_path, force='mesh')
    simp = trimesh.load(simplified_path, force='mesh')
    
    # Compute per-vertex errors
    errors = per_vertex_error(orig, simp)
    # Normalize to [0,1] for colormap
    err_norm = (errors - errors.min()) / (errors.max() - errors.min() + 1e-8)
    
    # Color vertices using colormap (RdYlBu_r: blue=low, red=high)
    colors = plt.cm.RdYlBu_r(err_norm)[:, :3]
    simp.visual.vertex_colors = (colors * 255).astype(np.uint8)
    
    # Plot
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=elevation, azim=azimuth)
    
    # Use Poly3DCollection for better color mapping
    verts = simp.vertices
    faces = simp.faces
    face_colors = colors[faces].mean(axis=1)
    mesh_collection = Poly3DCollection(verts[faces], alpha=0.9, linewidths=0, facecolors=face_colors)
    ax.add_collection3d(mesh_collection)
    
    ax.set_xlim(verts[:,0].min(), verts[:,0].max())
    ax.set_ylim(verts[:,1].min(), verts[:,1].max())
    ax.set_zlim(verts[:,2].min(), verts[:,2].max())
    ax.set_title(title, fontsize=12)
    ax.set_axis_off()
    
    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array(errors)
    cbar = plt.colorbar(sm, ax=ax, shrink=0.5, aspect=20)
    cbar.set_label("Geometric Error (Hausdorff distance)", fontsize=10)
    
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved error heatmap: {output_png}")

def main():
    parser = argparse.ArgumentParser(description='Generate error heatmap (blue=low, red=high)')
    parser.add_argument('--original', required=True, help='Path to original mesh (.obj)')
    parser.add_argument('--simplified', required=True, help='Path to simplified mesh (.obj)')
    parser.add_argument('--category', required=True, help='Category name (e.g., chair, airplane, table)')
    parser.add_argument('--output_dir', default='output', help='Directory to save images')
    parser.add_argument('--elevation', type=int, default=25, help='Camera elevation angle')
    parser.add_argument('--azimuth', type=int, default=45, help='Camera azimuth angle')
    args = parser.parse_args()
    
    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)
    
    # Determine if we are using pure QEM or hybrid (from the filename or argument)
    # We'll use the simplified path's stem to infer, but we'll just output with category and method.
    # For clarity, we can add a --method argument, but let's keep it simple: the user can rename.
    # We'll produce two images: one for pure QEM, one for hybrid. We'll run the script twice.
    # So we'll just output based on simplified file name.
    simp_name = Path(args.simplified).stem
    output_png = out_dir / f"error_{args.category}_{simp_name}.png"
    
    create_error_heatmap(args.original, args.simplified, output_png,
                         title=f"Geometric Error – {args.category} ({simp_name})",
                         elevation=args.elevation, azimuth=args.azimuth)

if __name__ == "__main__":
    main()