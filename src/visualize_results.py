"""
visualize_results.py - Generate qualitative visualizations with proper path handling.
"""

import numpy as np
import trimesh
import matplotlib.pyplot as plt
from pathlib import Path

def plot_mesh_with_importance(mesh_path, importance_path=None, output_png="importance_heatmap.png",
                              elevation=30, azimuth=45, figsize=(10, 8)):
    """Plot mesh with vertex colors representing importance."""
    mesh = trimesh.load(str(mesh_path), force='mesh')
    
    if importance_path and Path(importance_path).exists():
        importance = np.load(importance_path)
    elif hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
        colors = mesh.visual.vertex_colors
        importance = colors[:, 0] / 255.0
    else:
        importance = mesh.curvature
        if importance.max() - importance.min() > 1e-8:
            importance = (importance - importance.min()) / (importance.max() - importance.min())
        else:
            importance = np.zeros(len(mesh.vertices))
    
    colors = plt.cm.RdYlBu_r(importance)[:, :3]
    mesh.visual.vertex_colors = (colors * 255).astype(np.uint8)
    
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=elevation, azim=azimuth)
    
    # Plot mesh
    ax.plot_trisurf(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2],
                    triangles=mesh.faces, color='white', alpha=0.0)
    mesh.show(axes=ax)
    
    ax.set_title("Vertex Importance (Red = High)", fontsize=14)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    
    sm = plt.cm.ScalarMappable(cmap='RdYlBu_r', norm=plt.Normalize(0, 1))
    sm.set_array(importance)
    plt.colorbar(sm, ax=ax, shrink=0.5, aspect=20, label="Importance Score")
    
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved importance heatmap to {output_png}")

def compare_simplifications(original_path, qem_path, hybrid_path, output_png="comparison.png",
                            elevation=25, azimuth=45, figsize=(15, 5)):
    """Side-by-side comparison."""
    orig = trimesh.load(str(original_path), force='mesh')
    qem = trimesh.load(str(qem_path), force='mesh')
    hybrid = trimesh.load(str(hybrid_path), force='mesh')
    
    fig = plt.figure(figsize=figsize)
    
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.view_init(elev=elevation, azim=azimuth)
    ax1.plot_trisurf(orig.vertices[:, 0], orig.vertices[:, 1], orig.vertices[:, 2],
                     triangles=orig.faces, shade=True, color='lightblue', alpha=0.8)
    ax1.set_title(f"Original\n{len(orig.vertices)} verts, {len(orig.faces)} faces", fontsize=12)
    ax1.set_axis_off()
    
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.view_init(elev=elevation, azim=azimuth)
    ax2.plot_trisurf(qem.vertices[:, 0], qem.vertices[:, 1], qem.vertices[:, 2],
                     triangles=qem.faces, shade=True, color='lightgreen', alpha=0.8)
    ax2.set_title(f"Pure QEM\n{len(qem.vertices)} verts, {len(qem.faces)} faces", fontsize=12)
    ax2.set_axis_off()
    
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.view_init(elev=elevation, azim=azimuth)
    ax3.plot_trisurf(hybrid.vertices[:, 0], hybrid.vertices[:, 1], hybrid.vertices[:, 2],
                     triangles=hybrid.faces, shade=True, color='lightcoral', alpha=0.8)
    ax3.set_title(f"Hybrid (Ours)\n{len(hybrid.vertices)} verts, {len(hybrid.faces)} faces", fontsize=12)
    ax3.set_axis_off()
    
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved comparison to {output_png}")

def generate_all_visualizations():
    """Generate for chair, airplane, table using correct paths."""
    # Define test meshes (adjust names as needed)
    tests = [
        ("chair", "chair_0890.obj"),
        ("airplane", "airplane_0627.obj"),
        ("table", "table_0393.obj"),
    ]
    
    for cat, mesh_name in tests:
        # Paths
        original = Path(f"../data/processed/ModelNet40/{cat}/test/{mesh_name}")
        importance = original.with_suffix('.imp.npy')
        pure_qem = Path(f"pure_qem_{mesh_name}")
        hybrid = Path(f"hybrid_{mesh_name}")
        
        if not original.exists():
            print(f"Original mesh not found: {original}")
            continue
        if not pure_qem.exists():
            print(f"Pure QEM not found for {cat}. Run hybrid_simplify.py with --beta 0 first.")
            continue
        if not hybrid.exists():
            print(f"Hybrid not found for {cat}. Run hybrid_simplify.py with --beta 1.0 first.")
            continue
        if not importance.exists():
            print(f"Importance file not found: {importance}")
            continue
        
        print(f"\nProcessing {cat}...")
        plot_mesh_with_importance(original, importance, output_png=f"{cat}_importance.png")
        compare_simplifications(original, pure_qem, hybrid, output_png=f"{cat}_comparison.png")
    
    print("\nAll visualizations completed.")

if __name__ == "__main__":
    generate_all_visualizations()