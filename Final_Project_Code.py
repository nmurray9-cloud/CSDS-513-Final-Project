import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler


data = load_diabetes()
X, y = data.data, data.target


scaler = StandardScaler()
X = scaler.fit_transform(X)


X = np.hstack([np.ones((X.shape[0], 1)), X])
n, d = X.shape

n_iter = 100
def objective(theta, X, y):
    r = y - X @ theta
    return 0.5 * np.mean(r**2)

def gradient(theta, X, y):
    r = y - X @ theta
    return -X.T @ r / n


def gradient_descent(X, y, eta, n_iter=n_iter):
    theta = np.zeros(X.shape[1])
    history = []
    for _ in range(n_iter):
        history.append(objective(theta, X, y))
        theta = theta - eta * gradient(theta, X, y)
    history.append(objective(theta, X, y))
    return theta, np.array(history)


H = X.T @ X / n
lam_max = np.linalg.eigvalsh(H).max()
lam_min = np.linalg.eigvalsh(H).min()
print(f"lambda_max = {lam_max:.4f}, lambda_min = {lam_min:.4f}")
print(f"condition number = {lam_max/lam_min:.2f}")
print(f"stability limit: eta < {2/lam_max:.4f}")

learning_rates = {
    rf"small   ($\eta = 0.1/\lambda_{{\text{{max}}}}$)": 0.1 / lam_max,
    rf"optimal($\eta = 2.0/(\lambda_{{\text{{max}}}}+\lambda_{{\text{{min}}}})$)": 2 / (lam_max+lam_min),
    rf"moderate($\eta = 1.0/\lambda_{{\text{{max}}}}$)": 1.0 / lam_max,
    rf"large   ($\eta = 1.9/\lambda_{{\text{{max}}}}$)": 1.9 / lam_max,
}


fig, ax = plt.subplots(figsize=(9, 5))
for label, eta in learning_rates.items():
    theta, hist = gradient_descent(X, y, eta, n_iter=n_iter)
    ax.plot(hist, label=rf"{label},  $\eta=${eta:.3f}")
    print(f"{label}: final J = {hist[-1]:.4f}")

ax.set_xlabel("iteration")
ax.set_ylabel(rf"error  $J(\theta)$")
ax.set_title("Learning rates with convergence of error")
ax.set_yscale("log")
ax.set_yticks([10**4,10**3])
ax.legend()
ax.grid(True, which="both", ls=":", alpha=0.6)
plt.tight_layout()
plt.savefig("gd_learning_rates.png", dpi=130)
plt.show()



theta_div, hist_div = gradient_descent(X, y, eta=2.1/lam_max, n_iter=n_iter)

theta_osc, hist_osc = gradient_descent(X,y, eta=1.9/lam_max, n_iter=n_iter)


eta_osc = 1.9/lam_max
eta_div = 2.1/lam_max
theta = np.zeros(d)
theta_div = np.zeros(d)
traj_osc = []
traj_div = []

for _ in range(n_iter):
    traj_osc.append(theta[1])
    theta = theta - eta_osc * gradient(theta, X, y)
    traj_div.append(theta_div[1])
    theta_div = theta_div - eta_div * gradient(theta_div, X, y)

traj_osc = np.array(traj_osc)
traj_div = np.array(traj_div)
fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(traj_div, 'o-'); ax1.set_yscale("symlog")
ax1.set_title(rf"$\theta_2$ trajectory, $\eta = 2.1/\lambda_{{\text{{max}}}}$  (divergent)")
ax1.set_xlabel("iteration"); ax1.set_ylabel(rf"$\theta_2$")
plt.tight_layout(); plt.show()

fig, ax2 = plt.subplots(figsize=(9,5))
ax2.plot(traj_osc, "o-")
ax2.set_title(rf"$\theta_2$ trajectory, $\eta = 1.9/\lambda_{{\text{{max}}}}$ (oscillating)")
ax2.set_xlabel("iteration"); ax2.set_ylabel(rf"$\theta_2$")
plt.tight_layout(); plt.show()

fig, ax3 = plt.subplots(figsize=(9,5))
ax3.plot(hist_div, "-"); ax3.set_yscale('log')
ax3.set_title(rf"Learning rate with divergence of error, $\eta = 2.1/\lambda_{{\text{{max}}}}$")
ax3.set_xlabel("iteration"); ax3.set_ylabel(rf"error $J(\theta)$")
plt.tight_layout(); plt.show()
