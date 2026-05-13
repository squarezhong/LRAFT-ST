from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


def load_first_data_variable(mat_path: Path) -> tuple[str, np.ndarray]:
    data = loadmat(mat_path)
    keys = [key for key in data.keys() if not key.startswith("__")]
    if not keys:
        raise ValueError(f"No data variable found in {mat_path}")
    key = keys[0]
    return key, np.asarray(data[key])


def extract_image_pair(array: np.ndarray, sample_index: int = 0) -> tuple[np.ndarray, np.ndarray]:
    if array.ndim == 4 and array.shape[1] >= 2:
        sample = array[sample_index]
        return sample[0], sample[1]
    if array.ndim == 4 and array.shape[-1] >= 2:
        sample = array[sample_index]
        return sample[..., 0], sample[..., 1]
    if array.ndim == 3 and array.shape[0] >= 2:
        return array[0], array[1]
    if array.ndim == 3 and array.shape[-1] >= 2:
        return array[..., 0], array[..., 1]
    if array.ndim == 2:
        return array, array
    raise ValueError(f"Unsupported image array shape: {array.shape}")


def extract_flow_components(array: np.ndarray, sample_index: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if array.ndim == 4 and array.shape[1] >= 2:
        sample = array[sample_index]
        u = sample[0]
        v = sample[1]
    elif array.ndim == 4 and array.shape[-1] >= 2:
        sample = array[sample_index]
        u = sample[..., 0]
        v = sample[..., 1]
    elif array.ndim == 3 and array.shape[0] >= 2:
        u = array[0]
        v = array[1]
    elif array.ndim == 3 and array.shape[-1] >= 2:
        u = array[..., 0]
        v = array[..., 1]
    else:
        raise ValueError(f"Unsupported flow array shape: {array.shape}")
    magnitude = np.sqrt(u ** 2 + v ** 2)
    return u, v, magnitude


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a MATLAB .mat file from the LRAFT-ST dataset.")
    parser.add_argument("--mat", type=Path, default=Path("data/Dataset1/test_image_20.mat"), help="Path to the .mat file to visualize")
    parser.add_argument("--flow", type=Path, default=None, help="Optional flow .mat file to visualize alongside the image")
    parser.add_argument("--sample", type=int, default=0, help="Sample index to visualize")
    parser.add_argument("--output", type=Path, default=Path("res/test_image_20_visualization.png"), help="Output image path")
    args = parser.parse_args()

    image_key, image_data = load_first_data_variable(args.mat)
    image_a, image_b = extract_image_pair(image_data, sample_index=args.sample)

    flow_path = args.flow
    if flow_path is None:
        inferred = args.mat.with_name(args.mat.name.replace("image", "flow"))
        if inferred.exists():
            flow_path = inferred

    flow_key = None
    flow_u = flow_v = flow_mag = None
    if flow_path is not None and flow_path.exists():
        flow_key, flow_data = load_first_data_variable(flow_path)
        flow_u, flow_v, flow_mag = extract_flow_components(flow_data, sample_index=args.sample)

    if flow_u is None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
        panels = [
            (axes[0], image_a, f"{image_key}[{args.sample}, 0]"),
            (axes[1], image_b, f"{image_key}[{args.sample}, 1]"),
        ]
        for ax, panel, title in panels:
            im = ax.imshow(panel, cmap="gray")
            ax.set_title(title)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
        panels = [
            (axes[0, 0], image_a, f"{image_key}[{args.sample}, 0]", "gray"),
            (axes[0, 1], image_b, f"{image_key}[{args.sample}, 1]", "gray"),
            (axes[0, 2], flow_mag, f"{flow_key} magnitude", "viridis"),
            (axes[1, 0], flow_u, f"{flow_key} u", "coolwarm"),
            (axes[1, 1], flow_v, f"{flow_key} v", "coolwarm"),
        ]
        for ax, panel, title, cmap in panels:
            im = ax.imshow(panel, cmap=cmap)
            ax.set_title(title)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        axes[1, 2].axis("off")
        axes[1, 2].text(0.5, 0.5, f"sample {args.sample}", ha="center", va="center", fontsize=14)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"Saved visualization to {args.output}")


if __name__ == "__main__":
    main()