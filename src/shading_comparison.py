"""
shading_comparison.py - Render meshes with smooth shading.
Usage: python shading_comparison.py --pure <path> --hybrid <path> --original <path> --category <name> --output_dir <dir>
"""

import argparse
from pathlib import Path
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def render_shaded(mesh_path, output_png, title, elevation=25, azimuth=45):
    mesh = trimesh.load(mesh_path, force='mesh')
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=elevation, azim=azimuth)
    ax.plot_trisurf(mesh.vertices[:,0], mesh.vertices[:,1], mesh.vertices[:,2],
                    triangles=mesh.faces, shade=True, color='lightgray', alpha=0.9)
    ax.set_title(title)
    ax.set_axis_off()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved shaded render: {output_png}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pure', required=True, help='Path to pure QEM .obj')
    parser.add_argument('--hybrid', required=True, help='Path to hybrid .obj')
    parser.add_argument('--original', required=True, help='Path to original .obj')
    parser.add_argument('--category', required=True, help='Category name (chair, airplane, table)')
    parser.add_argument('--output_dir', default='output', help='Directory to save images')
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)

    cat = args.category.lower()
    render_shaded(args.pure, out_dir / f"shaded_{cat}_pure.png", f"Pure QEM – {cat}")
    render_shaded(args.hybrid, out_dir / f"shaded_{cat}_hybrid.png", f"Hybrid – {cat}")
    render_shaded(args.original, out_dir / f"shaded_{cat}_original.png", f"Original – {cat}")

if __name__ == "__main__":
    main()