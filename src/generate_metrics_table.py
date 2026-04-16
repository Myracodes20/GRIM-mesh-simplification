import pandas as pd
import numpy as np

df = pd.read_csv("full_results.csv")

# Compute additional metrics (if not present, compute from existing)
# Here we use qem_error and hybrid_error as Hausdorff (absolute)
# For relative error, we already have qem_rel_error, hybrid_rel_error
# For edge length variance, we would need mesh analysis – skip for now, add placeholders.

stats = {}
for method in ['qem', 'hybrid']:
    stats[method] = {
        'Median Rel. Error': df[f'{method}_rel_error'].median(),
        'Mean Rel. Error': df[f'{method}_rel_error'].mean(),
        'Std Dev': df[f'{method}_rel_error'].std(),
        'Hausdorff (abs)': df[f'{method}_error'].median(),
        'Runtime (s)': df[f'{method}_time'].mean(),
    }

# Print LaTeX table
print("\\begin{table}[htbp]")
print("\\centering")
print("\\caption{Multi‑metric comparison (40 test meshes)}")
print("\\begin{tabular}{lcc}")
print("\\hline")
print("Metric & Pure QEM & Hybrid (β=1.0) \\\\")
print("\\hline")
for metric in ['Median Rel. Error', 'Mean Rel. Error', 'Std Dev', 'Hausdorff (abs)', 'Runtime (s)']:
    print(f"{metric} & {stats['qem'][metric]:.4f} & {stats['hybrid'][metric]:.4f} \\\\")
print("\\hline")
print("\\end{tabular}")
print("\\end{table}")