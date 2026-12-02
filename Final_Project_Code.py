import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------
# 1. Load and prepare data
# ----------------------------------------------------------------------
data = load_diabetes()
X, y = data.data, data.target

# Standardize features (important: makes curvature ~O(1) so learning
# rates are interpretable and comparable across the three runs)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Add intercept column
X = np.hstack([np.ones((X.shape[0], 1)), X])
n, d = X.shape

# ----------------------------------------------------------------------
# 2. Least-squares objective and gradient
# ----------------------------------------------------------------------
def objective(theta, X, y):
    r = y - X @ theta
    return 0.5 * np.mean(r**2)

def gradient(theta, X, y):
    r = y - X @ theta
    return -X.T @ r / n

# ----------------------------------------------------------------------
# 3. Pure gradient descent
# ----------------------------------------------------------------------
def gradient_descent(X, y, eta, n_iter=200):
    theta = np.zeros(X.shape[1])
    history = []
    for _ in range(n_iter):
        history.append(objective(theta, X, y))
        theta = theta - eta * gradient(theta, X, y)
    history.append(objective(theta, X, y))
    return theta, np.array(history)

# ----------------------------------------------------------------------
# 4. Choose learning rates relative to the curvature
# ----------------------------------------------------------------------
# Largest eigenvalue of the Hessian  H = X^T X / n  sets the stability limit
H = X.T @ X / n
lam_max = np.linalg.eigvalsh(H).max()
lam_min = np.linalg.eigvalsh(H).min()
print(f"lambda_max = {lam_max:.4f}, lambda_min = {lam_min:.4f}")
print(f"condition number = {lam_max/lam_min:.2f}")
print(f"stability limit: eta < {2/lam_max:.4f}")

learning_rates = {
    rf"small   ($\eta = 0.1/\lambda_{{\text{{max}}}}$)": 0.1 / lam_max,
    rf"moderate($\eta = 1.0/\lambda_{{\text{{max}}}}$)": 1.0 / lam_max,
    rf"large   ($\eta = 1.9/\lambda_{{\text{{max}}}}$)": 1.9 / lam_max,
}

# ----------------------------------------------------------------------
# 5. Run and plot
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
for label, eta in learning_rates.items():
    theta, hist = gradient_descent(X, y, eta, n_iter=200)
    ax.plot(hist, label=rf"{label},  $\eta=${eta:.3f}")
    print(f"{label}: final J = {hist[-1]:.4f}")

ax.set_xlabel("iteration")
ax.set_ylabel(rf"objective  $J(\theta)$")
ax.set_title("Pure gradient descent: objective vs iteration")
ax.set_yscale("log")
ax.set_yticks([10**4,10**3])
ax.legend()
ax.grid(True, which="both", ls=":", alpha=0.6)
plt.tight_layout()
plt.savefig("gd_learning_rates.png", dpi=130)
plt.show()


# Divergent run
theta_div, hist_div = gradient_descent(X, y, eta=2.1/lam_max, n_iter=200)

# Per-iteration theta trace for oscillating rate
eta_osc = 1.9/lam_max
theta = np.zeros(d)
traj = []
for _ in range(50):
    traj.append(theta[1])
    theta = theta - eta_osc * gradient(theta, X, y)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(hist_div); axes[0].set_yscale("log")
axes[0].set_title(rf"$\eta = 2.1/\lambda_{{\text{{max}}}}$  (divergent)")
axes[0].set_xlabel("iteration"); axes[0].set_ylabel(rf"$J(\theta)$")

axes[1].plot(traj, "o-")
axes[1].set_title(rf"$\theta_2$ trajectory, $\eta = 1.9/\lambda_{{\text{{max}}}}$ (oscillating)")
axes[1].set_xlabel("iteration")
axes[1].set_ylabel(rf"$\theta_2$")
plt.tight_layout(); plt.show()

