"""
hybrid_simplify.py - Simplify a mesh using trained GNN importance + QEM.
Usage:
    python hybrid_simplify.py --mesh path/to/mesh.obj --category chair --model best_importance_model.pth
"""

import torch
import numpy as np
import trimesh
from pathlib import Path
import argparse

# Import your custom QEM and training utilities
from custom_qem_fixed import CustomQEMSimplifier
from train_importance_gnn import mesh_to_graph, CategoryGATv2

def load_model(model_path, in_channels, num_categories, device='cpu'):
    """Load trained GNN model."""
    model = CategoryGATv2(in_channels=in_channels, hidden_channels=64,
                        out_channels=1, num_categories=num_categories,
                        cat_embed_dim=16, heads=4)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict_importance(mesh, category_idx, model, device='cpu'):
    """Predict per-vertex importance using trained GNN."""
    graph = mesh_to_graph(mesh)
    graph = graph.to(device)
    cat_tensor = torch.tensor([category_idx], dtype=torch.long, device=device)
    with torch.no_grad():
        importance = model(graph.x, graph.edge_index, cat_tensor)
    return importance.cpu().numpy()

def hybrid_simplify(mesh_path, category_name, model, cat_to_idx,
                    target_faces=None, beta=1.0, device='cpu'):
    """
    Simplify mesh using hybrid cost = QEM_cost * (1 + beta * importance).
    
    Args:
        mesh_path: path to input .obj
        category_name: e.g., 'chair', 'airplane', 'table'
        model: trained CategoryGATv2
        cat_to_idx: dict mapping category name to index
        target_faces: desired face count (default: 25% of original)
        beta: weight for importance (higher = preserve important edges more)
        device: 'cuda' or 'cpu'
    
    Returns:
        vertices, faces, collapse_sequence, vertex_importance
    """
    mesh = trimesh.load(str(mesh_path), force='mesh')
    if target_faces is None:
        target_faces = max(10, len(mesh.faces) // 4)
    
    cat_idx = cat_to_idx[category_name]
    vertex_imp = predict_importance(mesh, cat_idx, model, device)
    
    # Define importance function for edges (average of its vertices)
    def importance_func(edge_key):
        v0, v1 = edge_key
        return (vertex_imp[v0] + vertex_imp[v1]) / 2.0
    
    # Create simplifier with importance_func
    simplifier = CustomQEMSimplifier(mesh.vertices, mesh.faces, importance_func=importance_func)
    # Override the hybrid cost to use beta
    original_hybrid = simplifier.get_hybrid_cost
    def hybrid_cost(self, v0, v1, qem_cost):
        key = (min(v0, v1), max(v0, v1))
        imp = importance_func(key)
        return qem_cost * (1.0 + beta * imp)
    simplifier.get_hybrid_cost = hybrid_cost.__get__(simplifier)
    
    verts, faces, collapse_seq = simplifier.simplify(target_faces=target_faces, verbose=True)
    return verts, faces, collapse_seq, vertex_imp

def main():
    parser = argparse.ArgumentParser(description="Hybrid mesh simplification with GNN importance")
    parser.add_argument('--mesh', type=str, required=True, help='Input .obj mesh')
    parser.add_argument('--category', type=str, required=True, help='Category (chair, airplane, table)')
    parser.add_argument('--model', type=str, default='best_importance_model.pth', help='Trained GNN model')
    parser.add_argument('--target_faces', type=int, default=None, help='Target number of faces')
    parser.add_argument('--beta', type=float, default=1.0, help='Importance weight (0 = pure QEM)')
    parser.add_argument('--output', type=str, default='hybrid_simplified.obj', help='Output OBJ file')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    
    # Define category mapping (must match training)
    cat_to_idx = {'chair': 0, 'airplane': 1, 'table': 2}
    if args.category not in cat_to_idx:
        raise ValueError(f"Category '{args.category}' not in mapping. Add it.")
    
    device = torch.device(args.device)
    
    # Load model
    sample_mesh = trimesh.load(args.mesh, force='mesh')
    sample_graph = mesh_to_graph(sample_mesh)
    in_channels = sample_graph.x.size(1)
    num_categories = len(cat_to_idx)
    model = load_model(args.model, in_channels, num_categories, device)
    
    # Run hybrid simplification
    verts, faces, seq, vertex_imp = hybrid_simplify(
        args.mesh, args.category, model, cat_to_idx,
        target_faces=args.target_faces, beta=args.beta, device=device
    )
    
    # Save simplified mesh
    out_mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    out_mesh.export(args.output)
    print(f"Saved simplified mesh to {args.output}")
    
    # Optional: save importance visualization (red = high importance)
    viz_mesh = trimesh.Trimesh(vertices=sample_mesh.vertices, faces=sample_mesh.faces)
    colors = np.zeros((len(vertex_imp), 3))
    colors[:, 0] = vertex_imp  # red channel
    viz_mesh.visual.vertex_colors = colors
    imp_output = args.output.replace('.obj', '_importance.obj')
    viz_mesh.export(imp_output)
    print(f"Saved importance visualization to {imp_output}")

if __name__ == '__main__':
    main()