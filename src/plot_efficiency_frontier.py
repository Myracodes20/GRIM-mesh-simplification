import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("full_results.csv")

# Define quality = 1 / (relative error + epsilon)
eps = 1e-6
qem_quality = 1 / (df['qem_rel_error'] + eps)
hyb_quality = 1 / (df['hybrid_rel_error'] + eps)

plt.figure(figsize=(8,5))
plt.scatter(df['qem_time'], qem_quality, label='Pure QEM', alpha=0.7, s=50)
plt.scatter(df['hybrid_time'], hyb_quality, label='Hybrid', alpha=0.7, s=50, c='orange')
plt.xlabel('Runtime (seconds)')
plt.ylabel('Quality (1 / Relative Error)')
plt.title('Efficiency Frontier: Quality vs. Speed')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('efficiency_frontier.png', dpi=300)
plt.show()