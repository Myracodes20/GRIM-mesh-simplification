import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline

# Data
betas = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
errors = np.array([0.41109, 0.41432, 0.41534, 0.41240, 0.41166])

# Create smooth curve (cubic spline)
beta_smooth = np.linspace(betas.min(), betas.max(), 100)
spl = make_interp_spline(betas, errors, k=3)  # cubic spline
error_smooth = spl(beta_smooth)

# Find minimum error point
min_idx = np.argmin(errors)
beta_opt = betas[min_idx]
error_opt = errors[min_idx]

# Plot
plt.figure(figsize=(8, 5))
plt.plot(beta_smooth, error_smooth, 'b-', linewidth=2, alpha=0.7, label='Trend (cubic spline)')
plt.scatter(betas, errors, color='red', s=80, zorder=5, label='Measured', edgecolors='black', linewidth=1)
plt.scatter(beta_opt, error_opt, color='green', s=120, zorder=6, marker='*', label=f'Minimum error at β={beta_opt}')

# Annotate optimal β
plt.annotate(f'β = {beta_opt}\nError = {error_opt:.5f}',
             xy=(beta_opt, error_opt),
             xytext=(beta_opt+0.3, error_opt+0.001),
             arrowprops=dict(arrowstyle='->', color='gray', lw=1),
             fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

# Highlight β=1.0 (chosen value)
plt.axvline(x=1.0, color='gray', linestyle='--', alpha=0.5, label='Chosen β=1.0')
plt.text(1.02, max(errors)-0.0005, 'β=1.0 (selected)', rotation=90, fontsize=9, alpha=0.7)

# Labels and title
plt.xlabel("β (importance weight)", fontsize=12)
plt.ylabel("Relative Hausdorff Error", fontsize=12)
plt.title("β Sensitivity on Geometric Fidelity (Chair Mesh)", fontsize=14)
plt.legend(loc='best', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig("beta_sensitivity_enhanced.png", dpi=300, bbox_inches='tight')
plt.show()

print(f"Optimal β (minimum error): {beta_opt}")
print(f"Relative error at β=0 (pure QEM): {errors[0]:.5f}")
print(f"Relative error at β=1.0 (chosen): {errors[2]:.5f}")
