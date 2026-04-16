"""
importance_labeler.py - Generate pseudo-labels from QEM collapse order.
"""

import numpy as np
import trimesh
from src.qem_simplifier import simplify_mesh_qem  # using PyMeshLab version
from pathlib import Path
import pymeshlab

def get_qem_collapse_order(input_mesh_path, target_faces=None, record_every=10):
    """
    Run QEM simplification and record the sequence of edge collapses.
    Returns a list of edge indices (as (v0,v1) tuples) in collapse order.
    """
    # Load mesh
    mesh = trimesh.load(input_mesh_path, force='mesh')
    original_faces = len(mesh.faces)
    if target_faces is None:
        target_faces = original_faces // 2  # simplify to half
    
    # Use PyMeshLab to get collapse order? PyMeshLab doesn't expose order directly.
    # We'll implement a simple incremental QEM that records order.
    # For now, we'll use a modified version of our earlier incremental QEM that records.
    # Given time, we'll implement a simpler approach: run QEM and track edge collapses
    # using a custom simplifier that logs each collapse.
    
    # We'll use the custom QEMSimplifier from earlier (the incremental one) but with logging.
    # Let's create a new class that inherits and records.
    
    from src.qem_simplifier_custom import QEMSimplifierWithLogging  # we'll create this
    simplifier = QEMSimplifierWithLogging(mesh.vertices, mesh.faces)
    verts, faces, collapse_sequence = simplifier.simplify(target_faces, record=True)
    
    # Assign importance: edges collapsed later get higher importance
    n_edges = len(collapse_sequence)
    importance_per_edge = {}
    for order, (v0, v1) in enumerate(collapse_sequence):
        # Normalize order to [0,1], where later = higher importance
        importance = order / (n_edges - 1) if n_edges > 1 else 1.0
        importance_per_edge[(min(v0,v1), max(v0,v1))] = importance
    
    # Map edge importance to vertex importance (average of incident edges)
    vertex_importance = np.zeros(len(mesh.vertices))
    edge_count = np.zeros(len(mesh.vertices))
    for (v0,v1), imp in importance_per_edge.items():
        vertex_importance[v0] += imp
        vertex_importance[v1] += imp
        edge_count[v0] += 1
        edge_count[v1] += 1
    vertex_importance /= np.maximum(edge_count, 1)
    
    return vertex_importance, importance_per_edge