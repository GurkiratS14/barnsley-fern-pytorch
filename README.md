# Barnsley's Fern (PyTorch)

A GPU-accelerated implementation of the classic [Barnsley fern](https://en.wikipedia.org/wiki/Barnsley_fern) fractal, generated with the **chaos game** / iterated function system (IFS) algorithm in PyTorch. Instead of plotting one point at a time, this version advances thousands of independent chains in parallel as a single batched tensor.

![Barnsley's fern generated via the chaos game](fern_preview.png)

## How it works

### The chaos game / IFS algorithm

The fern is the *attractor* of an iterated function system: a set of 4 contractive affine transformations that, applied repeatedly in random order to a point, cause its trajectory to trace out the fractal. Starting from an arbitrary point (here, the origin), each step:

1. Randomly picks one of the 4 transforms, weighted by its assigned probability.
2. Applies it to the current point to get the next point.
3. Records the new point and repeats.

Because every transform is a contraction, the trajectory converges onto the same attractor — the fern — regardless of where it started.

### The 4 affine transforms

Each transform has the form `[x', y'] = [[a, b], [c, d]] · [x, y] + [e, f]`:

| # | Matrix `[a b; c d]` | Translation `(e, f)` | Probability | Role |
|---|---|---|---|---|
| f1 | `[0.00, 0.00; 0.00, 0.16]` | `(0, 0)` | 0.01 | Draws the thin stem |
| f2 | `[0.85, 0.04; -0.04, 0.85]` | `(0, 1.6)` | 0.85 | Successively smaller copies of the whole fern |
| f3 | `[0.20, -0.26; 0.23, 0.22]` | `(0, 1.6)` | 0.07 | Largest left-hand leaflet |
| f4 | `[-0.15, 0.28; 0.26, 0.24]` | `(0, 0.44)` | 0.07 | Largest right-hand leaflet |

The probabilities are weighted roughly by how much area/detail each transform contributes (f2 dominates since it regenerates the whole frond at a slightly smaller scale each time), which is what keeps the sampled points from over- or under-representing any part of the fern.

### Parallelization

The classic chaos game is inherently sequential — one point, one running chain. This implementation instead runs **N independent chains in parallel** as a single `(N, 2)` tensor: at every step, each chain independently draws its own random transform (via one vectorized `torch.multinomial` call) and all chains are updated in one batched tensor op, on GPU when available (CUDA or Apple MPS). The result is a `(steps, N, 2)` history tensor — points from every chain across every step — rather than one long sequential trajectory.

## Setup

```bash
git clone https://github.com/GurkiratS14/barnsley-fern-pytorch.git
cd barnsley-fern-pytorch

python3 -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Then open `demo.ipynb` (e.g. in VS Code or JupyterLab) to generate the fern, visualize it, and explore the box-counting fractal dimension analysis.

## AI-assisted development

Parts of this project were developed with assistance from Claude (Anthropic). The prompts used during development are documented in [`prompt_logs/`](prompt_logs/).
