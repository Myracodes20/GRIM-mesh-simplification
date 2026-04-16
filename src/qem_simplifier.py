"""
qem_simplifier.py - QEM simplification using PyMeshLab.
"""

import pymeshlab
import trimesh
from pathlib import Path

def simplify_mesh_qem(input_obj_path, target_faces, output_dir="data/simplified/qem"):
    """
    Simplify a mesh using PyMeshLab's quadric edge collapse decimation.
    
    Args:
        input_obj_path: path to input .obj file
        target_faces: desired number of faces after simplification
        output_dir: directory to save simplified mesh (preserves subfolder structure)
    """
    input_path = Path(input_obj_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_obj_path}")
    
    # Load mesh into PyMeshLab
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(str(input_path))
    
    original_faces = ms.current_mesh().face_number()
    original_vertices = ms.current_mesh().vertex_number()
    print(f"Loaded {input_path.name}: {original_vertices} vertices, {original_faces} faces")
    
    # Apply quadric edge collapse decimation
    # target_faces: desired number of faces
    # preservenormal: preserve normals (optional)
    # qualitythr: quality threshold (default 0.3)
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=target_faces,
        preservenormal=True,
        qualitythr=0.3
    )
    
    simplified_faces = ms.current_mesh().face_number()
    simplified_vertices = ms.current_mesh().vertex_number()
    print(f"Simplified to: {simplified_vertices} vertices, {simplified_faces} faces")
    
    # Determine output path (preserve folder structure under output_dir)
    # Input is under data/processed/ModelNet40/...
    rel_part = input_path.relative_to(Path("data/processed/ModelNet40"))
    output_path = Path(output_dir) / rel_part
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save as OBJ
    ms.save_current_mesh(str(output_path))
    print(f"Saved to {output_path}")
    
    return output_path


def batch_simplify(input_root="data/processed/ModelNet40", target_faces=2000, output_dir="data/simplified/qem"):
    """
    Simplify all meshes in input_root recursively.
    """
    input_root = Path(input_root)
    if not input_root.exists():
        print(f"Error: Input directory {input_root} not found.")
        return
    
    obj_files = list(input_root.rglob("*.obj"))
    print(f"Found {len(obj_files)} meshes to simplify")
    
    for i, obj_path in enumerate(obj_files):
        print(f"\n[{i+1}/{len(obj_files)}] Processing {obj_path.relative_to(input_root)}...")
        try:
            simplify_mesh_qem(obj_path, target_faces, output_dir)
        except Exception as e:
            print(f"  Error: {e}")


if __name__ == "__main__":
    # Test on a single mesh
    import sys
    
    processed_root = Path("data/processed/ModelNet40")
    if not processed_root.exists():
        print("Error: data/processed/ModelNet40 not found. Run preprocess_meshes.py first.")
        sys.exit(1)
    
    obj_files = list(processed_root.rglob("*.obj"))
    if not obj_files:
        print("No .obj files found in data/processed/ModelNet40")
        sys.exit(1)
    
    test_file = obj_files[0]
    print(f"Testing QEM on: {test_file}\n")
    simplify_mesh_qem(test_file, target_faces=2000)