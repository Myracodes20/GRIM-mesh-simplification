import trimesh
import numpy as np
from scipy.spatial import cKDTree

def bounding_box_diagonal(mesh):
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

def relative_hausdorff(original_path, simplified_path):
    orig = trimesh.load(original_path, force='mesh')
    simp = trimesh.load(simplified_path, force='mesh')
    error = hausdorff_distance(orig, simp)
    bbox_diag = bounding_box_diagonal(orig)
    return error / bbox_diag

# Compute errors
betas = [0.0, 0.5, 1.0, 1.5, 2.0]
for beta in betas:
    simp_path = f"beta_{beta}_chair.obj"
    try:
        err = relative_hausdorff("../data/processed/ModelNet40/chair/test/chair_0890.obj", simp_path)
        print(f"β={beta}: relative error = {err:.5f}")
    except FileNotFoundError:
        print(f"β={beta}: file not found, run hybrid_simplify.py first")