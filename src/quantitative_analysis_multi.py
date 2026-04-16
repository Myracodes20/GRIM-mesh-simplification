"""
quantitative_analysis_multi.py - Compare pure QEM vs hybrid across multiple categories.
"""

import time
import csv
import argparse
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree
import torch

from hybrid_simplify import load_model, mesh_to_graph, predict_importance
from custom_qem_fixed import CustomQEMSimplifier

def bounding_box_diagonal(mesh):
    """Diagonal of mesh bounding box."""
    bbox = mesh.bounds
    return np.linalg.norm(bbox[1] - bbox[0])

def hausdorff_distance(mesh_a, mesh_b, sample_points=5000):
    points_a = mesh_a.sample(sample_points)
    points_b = mesh_b.sample(sample_points)
    tree_b = cKDTree(points_b)
    dist_a, _ = tree_b.query(points_a)
    tree_a = cKDTree(points_a)
    dist_b, _ = tree_a.query(points_b)
    return max(dist_a.max(), dist_b.max())

def simplify_pure_qem(mesh, target_faces):
    simplifier = CustomQEMSimplifier(mesh.vertices, mesh.faces, importance_func=None)
    start = time.time()
    verts, faces, _ = simplifier.simplify(target_faces=target_faces, verbose=False)
    elapsed = time.time() - start
    return verts, faces, elapsed

def simplify_hybrid(mesh, category_name, model, cat_to_idx, target_faces, beta=1.0, device='cpu'):
    cat_idx = cat_to_idx[category_name]
    vertex_imp = predict_importance(mesh, cat_idx, model, device)
    def importance_func(edge_key):
        v0, v1 = edge_key
        return (vertex_imp[v0] + vertex_imp[v1]) / 2.0
    simplifier = CustomQEMSimplifier(mesh.vertices, mesh.faces, importance_func=importance_func)
    def hybrid_cost(self, v0, v1, qem_cost):
        key = (min(v0, v1), max(v0, v1))
        imp = importance_func(key)
        return qem_cost * (1.0 + beta * imp)
    simplifier.get_hybrid_cost = hybrid_cost.__get__(simplifier)
    start = time.time()
    verts, faces, _ = simplifier.simplify(target_faces=target_faces, verbose=False)
    elapsed = time.time() - start
    return verts, faces, elapsed

def analyze_mesh(mesh_path, category, model, cat_to_idx, target_faces, device='cpu'):
    mesh = trimesh.load(str(mesh_path), force='mesh')
    original_faces = len(mesh.faces)
    bbox_diag = bounding_box_diagonal(mesh)
    
    # Pure QEM
    verts_qem, faces_qem, time_qem = simplify_pure_qem(mesh, target_faces)
    mesh_qem = trimesh.Trimesh(vertices=verts_qem, faces=faces_qem)
    error_qem = hausdorff_distance(mesh, mesh_qem)
    rel_error_qem = error_qem / bbox_diag
    
    # Hybrid
    verts_hyb, faces_hyb, time_hyb = simplify_hybrid(mesh, category, model, cat_to_idx, target_faces, device=device)
    mesh_hyb = trimesh.Trimesh(vertices=verts_hyb, faces=faces_hyb)
    error_hyb = hausdorff_distance(mesh, mesh_hyb)
    rel_error_hyb = error_hyb / bbox_diag
    
    return {
        'file': mesh_path.name,
        'category': category,
        'original_faces': original_faces,
        'qem_faces': len(faces_qem),
        'hybrid_faces': len(faces_hyb),
        'qem_reduction': (1 - len(faces_qem)/original_faces)*100,
        'hybrid_reduction': (1 - len(faces_hyb)/original_faces)*100,
        'qem_error': error_qem,
        'hybrid_error': error_hyb,
        'qem_rel_error': rel_error_qem,
        'hybrid_rel_error': rel_error_hyb,
        'qem_time': time_qem,
        'hybrid_time': time_hyb,
        'bbox_diag': bbox_diag
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--categories', nargs='+', default=['chair', 'airplane', 'table'],
                        help='Categories to evaluate')
    parser.add_argument('--test_dir_root', type=str, default='../data/processed/ModelNet40',
                        help='Root directory containing category subfolders')
    parser.add_argument('--model', type=str, default='best_importance_model.pth')
    parser.add_argument('--output', type=str, default='multi_category_results.csv')
    parser.add_argument('--target_faces', type=int, default=None)
    parser.add_argument('--max_meshes_per_cat', type=int, default=5)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()
    
    device = torch.device(args.device)
    cat_to_idx = {cat: i for i, cat in enumerate(args.categories)}
    
    # Load model
    sample_dir = Path(args.test_dir_root) / args.categories[0]
    sample_file = list(sample_dir.glob('**/*.obj'))[0]
    sample_mesh = trimesh.load(sample_file, force='mesh')
    sample_graph = mesh_to_graph(sample_mesh)
    in_channels = sample_graph.x.size(1)
    model = load_model(args.model, in_channels, len(args.categories), device)
    
    all_results = []
    for cat in args.categories:
        cat_dir = Path(args.test_dir_root) / cat / 'test'
        if not cat_dir.exists():
            print(f"Directory {cat_dir} not found, skipping.")
            continue
        test_files = list(cat_dir.glob('*.obj'))[:args.max_meshes_per_cat]
        print(f"\nProcessing {len(test_files)} meshes for category: {cat}")
        for f in test_files:
            print(f"  {f.name}...")
            target = args.target_faces
            if target is None:
                tmp = trimesh.load(f, force='mesh')
                target = max(10, len(tmp.faces) // 4)
            res = analyze_mesh(f, cat, model, cat_to_idx, target, device)
            all_results.append(res)
            print(f"    QEM: faces={res['qem_faces']}, rel_err={res['qem_rel_error']:.4f}, time={res['qem_time']:.2f}s")
            print(f"    Hybrid: faces={res['hybrid_faces']}, rel_err={res['hybrid_rel_error']:.4f}, time={res['hybrid_time']:.2f}s")
    
    # Save CSV
    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    
    # Summary statistics
    print("\n=== SUMMARY ACROSS ALL CATEGORIES ===")
    qem_errors = [r['qem_rel_error'] for r in all_results]
    hyb_errors = [r['hybrid_rel_error'] for r in all_results]
    print(f"Mean relative error: QEM = {np.mean(qem_errors):.4f}, Hybrid = {np.mean(hyb_errors):.4f}")
    print(f"Median relative error: QEM = {np.median(qem_errors):.4f}, Hybrid = {np.median(hyb_errors):.4f}")
    print(f"Std dev: QEM = {np.std(qem_errors):.4f}, Hybrid = {np.std(hyb_errors):.4f}")
    print(f"Hybrid error is {np.mean(hyb_errors)/np.mean(qem_errors):.2f}x of QEM error (lower is better)")

if __name__ == '__main__':
    main()