"""
generate_heatmaps.py - Create importance heatmaps for chair, airplane, table.
Run from the src folder.
"""

import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pathlib import Path

def create_heatmap(mesh_path, importance_path, output_png, elevation=25, azimuth=45):
    print(f"  Loading mesh: {mesh_path}")
    mesh = trimesh.load(mesh_path, force='mesh')
    print(f"    Vertices: {len(mesh.vertices)}, Faces: {len(mesh.faces)}")
    
    print(f"  Loading importance: {importance_path}")
    importance = np.load(importance_path)
    print(f"    Importance range: {importance.min():.3f} to {importance.max():.3f}")
    
    # Normalize to [0,1] for colormap
    imp_norm = (importance - importance.min()) / (importance.max() - importance.min() + 1e-8)
    
    # Create figure
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=elevation, azim=azimuth)
    
    # Get vertices and faces
    verts = mesh.vertices
    faces = mesh.faces
    
    # Map importance to colors using colormap
    cmap = plt.cm.RdYlBu_r
    colors = cmap(imp_norm)
    # Average vertex colors per face for face coloring
    face_colors = colors[faces].mean(axis=1)
    
    # Create Poly3DCollection
    mesh_collection = Poly3DCollection(verts[faces], alpha=0.9, linewidths=0, facecolors=face_colors)
    ax.add_collection3d(mesh_collection)
    
    # Auto-scale axes
    ax.set_xlim(verts[:,0].min(), verts[:,0].max())
    ax.set_ylim(verts[:,1].min(), verts[:,1].max())
    ax.set_zlim(verts[:,2].min(), verts[:,2].max())
    
    ax.set_title(f"Importance Heatmap: {Path(mesh_path).stem}\n(Red = High, Blue = Low)", fontsize=12)
    ax.set_axis_off()
    
    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array(importance)
    cbar = plt.colorbar(sm, ax=ax, shrink=0.5, aspect=20)
    cbar.set_label("Importance Score", fontsize=10)
    
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_png}")

def main():
    base = Path("../data/processed/ModelNet40")
    
    # Use exact filenames you have
    candidates = [
        ("chair", "chair_0890.obj", "chair_0890.imp.npy"),
        ("airplane", "airplane_0627.obj", "airplane_0627.imp.npy"),
        ("table", "table_0393.obj", "table_0393.imp.npy"),
    ]
    
    for cat, obj_file, imp_file in candidates:
        obj_path = base / cat / "test" / obj_file
        imp_path = base / cat / "test" / imp_file
        out_png = f"{cat}_importance.png"
        
        print(f"\nProcessing {cat}...")
        if obj_path.exists() and imp_path.exists():
            create_heatmap(obj_path, imp_path, out_png)
        else:
            print(f"  Missing: obj exists? {obj_path.exists()}, imp exists? {imp_path.exists()}")
            # Show what's available to help
            test_dir = base / cat / "test"
            if test_dir.exists():
                objs = list(test_dir.glob("*.obj"))
                imps = list(test_dir.glob("*.imp.npy"))
                print(f"  Available .obj files (first 3): {[f.name for f in objs[:3]]}")
                print(f"  Available .imp files (first 3): {[f.name for f in imps[:3]]}")

if __name__ == "__main__":
    main()