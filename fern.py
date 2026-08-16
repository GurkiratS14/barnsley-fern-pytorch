import numpy as np
import matplotlib.pyplot as plt

# Coefficients for the 4 affine transforms: (a, b, c, d, e, f, probability)
TRANSFORMS = [
    (0.00,  0.00, 0.00, 0.16, 0, 0,    0.01),  # stem
    (0.85,  0.04, -0.04, 0.85, 0, 1.6, 0.85),  # successively smaller leaflets
    (0.20, -0.26, 0.23, 0.22, 0, 1.6,  0.07),  # largest left-hand leaflet
    (-0.15, 0.28, 0.26, 0.24, 0, 0.44, 0.07),  # largest right-hand leaflet
]

N_ITER = 100_000

def generate_fern(n_iter=N_ITER, seed=None):
    rng = np.random.default_rng(seed)

    coeffs = np.array([t[:6] for t in TRANSFORMS])
    probs = np.array([t[6] for t in TRANSFORMS])

    choices = rng.choice(len(TRANSFORMS), size=n_iter, p=probs)

    points = np.empty((n_iter, 2))
    x, y = 0.0, 0.0
    for i, idx in enumerate(choices):
        a, b, c, d, e, f = coeffs[idx]
        x, y = a * x + b * y + e, c * x + d * y + f
        points[i] = (x, y)

    return points

def plot_fern(points):
    plt.figure(figsize=(6, 10))
    plt.scatter(points[:, 0], points[:, 1], s=0.2, c="green", linewidths=0)
    plt.axis("off")
    plt.gca().set_aspect("equal")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    points = generate_fern()
    plot_fern(points)
