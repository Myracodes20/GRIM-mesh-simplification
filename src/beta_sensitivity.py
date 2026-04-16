"""
beta_sensitivity.py - Run hybrid simplification with different β values,
compute relative Hausdorff error, and plot sensitivity curve.
Usage: python beta_sensitivity.py
"""

import subprocess
import numpy as np
import trimesh
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from pathlib import Path

# ------------------------------------------------------------
# Hausdorff distance functions (same as used in quantitative analysis)
# ------------------------------------------------------------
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

# ------------------------------------------------------------
# Main sensitivity loop
# ------------------------------------------------------------
def main():
    # Configuration
    test_mesh = "../data/processed/ModelNet40/chair/test/chair_0890.obj"
    category = "chair"
    betas = [0.0, 0.5, 1.0, 1.5, 2.0]
    results = []

    print("Running β sensitivity analysis...")
    for beta in betas:
        output_obj = f"beta_{beta}_chair.obj"
        print(f"  β = {beta} → {output_obj}")
        # Run hybrid_simplify.py
        cmd = [
            "python", "hybrid_simplify.py",
            "--mesh", test_mesh,
            "--category", category,
            "--beta", str(beta),
            "--output", output_obj,
            "--device", "cpu"   # change to "cuda" if GPU available
        ]
        subprocess.run(cmd, check=True)
        # Compute relative error
        rel_err = relative_hausdorff(test_mesh, output_obj)
        results.append({"beta": beta, "relative_hausdorff": rel_err})
        print(f"    Relative Hausdorff error: {rel_err:.5f}")

    # Save results
    df = pd.DataFrame(results)
    df.to_csv("beta_sensitivity.csv", index=False)
    print("\nResults saved to beta_sensitivity.csv")

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(df["beta"], df["relative_hausdorff"], marker='o', linestyle='-', linewidth=2)
    plt.xlabel("β (importance weight)", fontsize=12)
    plt.ylabel("Relative Hausdorff Error", fontsize=12)
    plt.title("β Sensitivity: Effect on Geometric Fidelity (Chair Mesh)", fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig("beta_sensitivity.png", dpi=300)
    plt.show()
    print("Plot saved to beta_sensitivity.png")

if __name__ == "__main__":
    main()