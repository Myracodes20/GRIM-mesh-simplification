import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("full_results.csv")

# Sort by relative error
qem_errors = np.sort(df['qem_rel_error'].dropna())
hyb_errors = np.sort(df['hybrid_rel_error'].dropna())

# Cumulative percentage
y_qem = np.arange(1, len(qem_errors)+1) / len(qem_errors) * 100
y_hyb = np.arange(1, len(hyb_errors)+1) / len(hyb_errors) * 100

plt.figure(figsize=(8,5))
plt.plot(qem_errors, y_qem, label='Pure QEM', linewidth=2)
plt.plot(hyb_errors, y_hyb, label='Hybrid (β=1.0)', linewidth=2)
plt.xlabel('Relative Hausdorff Error')
plt.ylabel('Cumulative Percentage of Meshes (%)')
plt.title('Cumulative Error Distribution (40 Test Meshes)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('cumulative_error.png', dpi=300)
plt.show()