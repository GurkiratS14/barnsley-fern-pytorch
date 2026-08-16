import torch
import matplotlib.pyplot as plt

# Coefficients for the 4 affine transforms: (a, b, c, d, e, f, probability)
TRANSFORMS = [
    (0.00,  0.00, 0.00, 0.16, 0.0, 0.0,   0.01),  # stem
    (0.85,  0.04, -0.04, 0.85, 0.0, 1.6,  0.85),  # successively smaller leaflets
    (0.20, -0.26, 0.23, 0.22, 0.0, 1.6,   0.07),  # largest left-hand leaflet
    (-0.15, 0.28, 0.26, 0.24, 0.0, 0.44,  0.07),  # largest right-hand leaflet
]

N_CHAINS = 10_000
N_STEPS = 20  # 10,000 chains x 20 steps = 200,000 points total

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def generate_fern(n_chains=N_CHAINS, n_steps=N_STEPS, device=None, seed=None):
    device = device or get_device()
    if seed is not None:
        torch.manual_seed(seed)

    coeffs = torch.tensor([t[:6] for t in TRANSFORMS], dtype=torch.float32, device=device)  # (4, 6)
    probs = torch.tensor([t[6] for t in TRANSFORMS], dtype=torch.float32, device=device)     # (4,)

    points = torch.zeros(n_chains, 2, device=device)          # (N, 2), all chains start at (0, 0)
    history = torch.empty(n_steps, n_chains, 2, device=device)

    for step in range(n_steps):
        idx = torch.multinomial(probs, n_chains, replacement=True)  # (N,) transform id per chain
        a, b, c, d, e, f = coeffs[idx].unbind(dim=1)                # each (N,)
        x, y = points[:, 0], points[:, 1]
        new_x = a * x + b * y + e
        new_y = c * x + d * y + f
        points = torch.stack((new_x, new_y), dim=1)
        history[step] = points

    return history  # (n_steps, n_chains, 2), still on device

def plot_fern(history):
    points = history.reshape(-1, 2).cpu().numpy()
    plt.figure(figsize=(6, 10))
    plt.scatter(points[:, 0], points[:, 1], s=0.2, c="green", linewidths=0)
    plt.axis("off")
    plt.gca().set_aspect("equal")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    device = get_device()
    print(f"Using device: {device}")
    history = generate_fern(device=device)
    plot_fern(history)
