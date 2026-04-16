"""
wireframe_comparison.py - Generate wireframe comparison images.
Usage: python wireframe_comparison.py --pure <path> --hybrid <path> --original <path> --output <png>
"""

import argparse
from pathlib import Path
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def plot_wireframe(mesh_path, output_png, title, elevation=25, azimuth=45):
    mesh = trimesh.load(mesh_path, force='mesh')
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=elevation, azim=azimuth)
    # Draw edges
    for edge in mesh.edges_unique:
        ax.plot3D(*zip(mesh.vertices[edge[0]], mesh.vertices[edge[1]]),
                  color='black', linewidth=0.5)
    ax.set_title(title)
    ax.set_axis_off()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved wireframe: {output_png}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pure', required=True, help='Path to pure QEM simplified .obj')
    parser.add_argument('--hybrid', required=True, help='Path to hybrid simplified .obj')
    parser.add_argument('--original', required=True, help='Path to original .obj (optional, for reference)')
    parser.add_argument('--output_dir', default='output', help='Directory to save images')
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)

    plot_wireframe(args.pure, out_dir / "wireframe_pure.png", "Pure QEM – slivers visible")
    plot_wireframe(args.hybrid, out_dir / "wireframe_hybrid.png", "Hybrid – regular triangles")
    # Optionally also plot original
    if Path(args.original).exists():
        plot_wireframe(args.original, out_dir / "wireframe_original.png", "Original mesh")

if __name__ == "__main__":
    main()