"""
quantitative_analysis.py - Compare pure QEM vs hybrid simplification.
Usage: python quantitative_analysis.py --test_dir ../data/processed/ModelNet40/chair/test --category chair --model best_importance_model.pth --output results.csv
"""

import time
import csv
import argparse
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree
import torch

# Import hybrid components
from hybrid_simplify import load_model, mesh_to_graph, predict_importance
from custom_qem_fixed import CustomQEMSimplifier

def hausdorff_distance(mesh_a, mesh_b, sample_points=5000):
    """Approximate Hausdorff distance by sampling points on surfaces."""
    points_a = mesh_a.sample(sample_points)
    points_b = mesh_b.sample(sample_points)
    tree_b = cKDTree(points_b)
    dist_a, _ = tree_b.query(points_a)
    tree_a = cKDTree(points_a)
    dist_b, _ = tree_a.query(points_b)
    return max(dist_a.max(), dist_b.max())

def simplify_pure_qem(mesh, target_faces):
    """Run custom QEM without importance (beta=0)."""
    simplifier = CustomQEMSimplifier(mesh.vertices, mesh.faces, importance_func=None)
    start = time.time()
    verts, faces, _ = simplifier.simplify(target_faces=target_faces, verbose=False)
    elapsed = time.time() - start
    return verts, faces, elapsed

def simplify_hybrid(mesh, category_name, model, cat_to_idx, target_faces, beta=1.0, device='cpu'):
    """Run hybrid simplification using trained GNN."""
    cat_idx = cat_to_idx[category_name]
    vertex_imp = predict_importance(mesh, cat_idx, model, device)
    
    def importance_func(edge_key):
        v0, v1 = edge_key
        return (vertex_imp[v0] + vertex_imp[v1]) / 2.0
    
    simplifier = CustomQEMSimplifier(mesh.vertices, mesh.faces, importance_func=importance_func)
    # Override hybrid cost to use beta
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
    """Run both methods on a single mesh and return metrics."""
    mesh = trimesh.load(str(mesh_path), force='mesh')
    original_faces = len(mesh.faces)
    
    # Pure QEM
    verts_qem, faces_qem, time_qem = simplify_pure_qem(mesh, target_faces)
    mesh_qem = trimesh.Trimesh(vertices=verts_qem, faces=faces_qem)
    error_qem = hausdorff_distance(mesh, mesh_qem)
    
    # Hybrid
    verts_hyb, faces_hyb, time_hyb = simplify_hybrid(mesh, category, model, cat_to_idx, target_faces, device=device)
    mesh_hyb = trimesh.Trimesh(vertices=verts_hyb, faces=faces_hyb)
    error_hyb = hausdorff_distance(mesh, mesh_hyb)
    
    return {
        'file': mesh_path.name,
        'original_faces': original_faces,
        'qem_faces': len(faces_qem),
        'hybrid_faces': len(faces_hyb),
        'qem_reduction': (1 - len(faces_qem)/original_faces)*100,
        'hybrid_reduction': (1 - len(faces_hyb)/original_faces)*100,
        'qem_error': error_qem,
        'hybrid_error': error_hyb,
        'qem_time': time_qem,
        'hybrid_time': time_hyb
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_dir', type=str, required=True, help='Directory containing test .obj files')
    parser.add_argument('--category', type=str, required=True, help='Category name (chair, airplane, table)')
    parser.add_argument('--model', type=str, default='best_importance_model.pth', help='Trained GNN model')
    parser.add_argument('--output', type=str, default='quantitative_results.csv', help='Output CSV file')
    parser.add_argument('--target_faces', type=int, default=None, help='Target face count (default 25% of original)')
    parser.add_argument('--max_meshes', type=int, default=5, help='Number of test meshes to process')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    # Category mapping (must match training)
    cat_to_idx = {'chair':0, 'airplane':1, 'table':2}
    if args.category not in cat_to_idx:
        raise ValueError(f"Category {args.category} not in mapping.")
    
    # Load GNN model
    sample_mesh = trimesh.load(list(Path(args.test_dir).glob('*.obj'))[0], force='mesh')
    sample_graph = mesh_to_graph(sample_mesh)
    in_channels = sample_graph.x.size(1)
    num_cats = len(cat_to_idx)
    model = load_model(args.model, in_channels, num_cats, device)
    
    # Find test meshes
    test_files = list(Path(args.test_dir).glob('*.obj'))[:args.max_meshes]
    print(f"Found {len(test_files)} test meshes. Running analysis...")
    
    results = []
    for f in test_files:
        print(f"Processing {f.name}...")
        target = args.target_faces
        if target is None:
            mesh_tmp = trimesh.load(f, force='mesh')
            target = max(10, len(mesh_tmp.faces) // 4)
        res = analyze_mesh(f, args.category, model, cat_to_idx, target, device)
        results.append(res)
        print(f"  QEM: {res['qem_faces']} faces, error={res['qem_error']:.4f}, time={res['qem_time']:.2f}s")
        print(f"  Hybrid: {res['hybrid_faces']} faces, error={res['hybrid_error']:.4f}, time={res['hybrid_time']:.2f}s")
    
    # Save to CSV
    with open(args.output, 'w', newline='') as csvfile:
        fieldnames = ['file', 'original_faces', 'qem_faces', 'hybrid_faces',
                      'qem_reduction', 'hybrid_reduction', 'qem_error', 'hybrid_error',
                      'qem_time', 'hybrid_time']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"\nResults saved to {args.output}")
    
    # Print summary table
    print("\n=== SUMMARY ===")
    avg_qem_err = np.mean([r['qem_error'] for r in results])
    avg_hyb_err = np.mean([r['hybrid_error'] for r in results])
    avg_qem_time = np.mean([r['qem_time'] for r in results])
    avg_hyb_time = np.mean([r['hybrid_time'] for r in results])
    print(f"Average Hausdorff error: QEM = {avg_qem_err:.4f}, Hybrid = {avg_hyb_err:.4f}")
    print(f"Average runtime: QEM = {avg_qem_time:.2f}s, Hybrid = {avg_hyb_time:.2f}s")
    print(f"Hybrid error is {avg_hyb_err/avg_qem_err:.2f}x of QEM error (higher = worse geometrically)")

if __name__ == '__main__':
    main()