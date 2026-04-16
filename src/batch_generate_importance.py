"""
Batch generate importance labels for multiple meshes using your custom QEM.
"""

import numpy as np
import trimesh
from pathlib import Path
from tqdm import tqdm
from custom_qem_fixed import CustomQEMSimplifier

def generate_importance_for_mesh(obj_path, target_faces=None, force_recompute=False):
    """Generate vertex importance for a single mesh and save .imp.npy file."""
    obj_path = Path(obj_path)
    label_path = obj_path.with_suffix('.imp.npy')
    if not force_recompute and label_path.exists():
        return
    
    mesh = trimesh.load(str(obj_path), force='mesh')
    if target_faces is None:
        target_faces = max(10, len(mesh.faces) // 4)
    
    simplifier = CustomQEMSimplifier(mesh.vertices, mesh.faces, importance_func=None)
    verts, faces, collapse_seq = simplifier.simplify(target_faces=target_faces, verbose=False)
    vertex_imp, _ = CustomQEMSimplifier.compute_importance_from_collapse_sequence(
        mesh.vertices, mesh.faces, collapse_seq
    )
    np.save(label_path, vertex_imp)
    print(f"Saved: {label_path}")

def batch_generate(input_root='data/processed/ModelNet40', categories=['chair', 'airplane', 'table'],max_per_category=100,force_recompute=False):
    """Loop over categories and meshes, generate importance labels."""
    input_root = Path(input_root)
    for cat in categories:
        cat_dir = input_root / cat
        if not cat_dir.exists():
            print(f"Category {cat} not found, skipping.")
            continue
        obj_files = list(cat_dir.rglob('*.obj'))
        if max_per_category:
            obj_files = obj_files[:max_per_category]
        print(f"Processing {len(obj_files)} meshes for category: {cat}")
        for obj_path in tqdm(obj_files, desc=cat):
            generate_importance_for_mesh(obj_path, force_recompute=force_recompute)

if __name__ == "__main__":
    batch_generate(categories=['chair', 'airplane', 'table'], max_per_category=100,force_recompute=True)