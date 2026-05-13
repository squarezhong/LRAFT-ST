#!/usr/bin/env python3
"""
Export LRAFT-ST to a standalone TorchScript (.pt) file via JIT tracing.

This script wraps the original LRAFT_ST model in a trace-friendly adapter that:
  1. Freezes runtime `args` as hard constants (iters=12, amp=False, test=1).
  2. Accepts two separate single-channel grayscale tensors [B, 1, H, W] instead
     of the original stacked 2-channel input.
  3. Returns only the final iteration's upsampled flow tensor [B, 2, H, W],
     discarding the variable-length list that JIT tracing cannot handle.
  4. Strips the `with autocast(...)` context manager to avoid tracing issues.

Usage
-----
    cd ~/Documents/Code/LRAFT-ST
    python export_lraft_jit.py                         # uses default checkpoint
    python export_lraft_jit.py --ckpt path/to/ckpt.tar # custom checkpoint
    python export_lraft_jit.py --iters 8               # fewer GRU iterations
    python export_lraft_jit.py --output my_model.pt    # custom output name

The resulting .pt file is self-contained and can be loaded anywhere with
``torch.jit.load(...)`` — no dependency on the LRAFT-ST source tree.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so relative imports inside the
# LRAFT-ST package resolve correctly.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# We import the concrete model class; this is only needed at export time.
import importlib
_lraft_module = importlib.import_module("LRAFT-ST.RAFT_threshold")
LRAFT_ST = _lraft_module.LRAFT_ST
CorrBlock = _lraft_module.CorrBlock


# ═══════════════════════════════════════════════════════════════════════════
# JIT-friendly wrapper
# ═══════════════════════════════════════════════════════════════════════════
class LRAFT_JIT_Wrapper(nn.Module):
    """Trace-safe wrapper around :class:`LRAFT_ST`.

    All dynamic features that break ``torch.jit.trace`` are removed here:
    * ``args`` namespace is dissolved — its values are baked in as constants.
    * The ``autocast`` context manager is stripped (tracing runs in fp32).
    * The variable-length ``flow_predictions`` list is replaced by the single
      final-iteration flow tensor.

    The wrapper's ``forward`` signature is ``(image1, image2)`` where each
    input is a ``[B, 1, H, W]`` float tensor in ``[0, 1]``.
    """

    def __init__(self, model: LRAFT_ST, iters: int = 12) -> None:
        super().__init__()
        # Steal all sub-modules from the original model so their parameters
        # are registered under *this* Module's state_dict.
        self.fnet = model.fnet
        self.cnet = model.cnet
        self.update_block = model.update_block

        # Dimensions copied verbatim from LRAFT_ST.__init__
        self.hidden_dim1: int = model.hidden_dim1
        self.context_dim1: int = model.context_dim1
        self.hidden_dim2: int = model.hidden_dim2
        self.context_dim2: int = model.context_dim2
        self.corr_levels: int = model.corr_levels
        self.corr_radius: int = model.corr_radius

        # Freeze iteration count as a Python int so JIT can unroll the loop.
        self.iters: int = iters

    # -- helpers (copied from LRAFT_ST to keep this module self-contained) --

    @staticmethod
    def _coords_grid(batch: int, ht: int, wd: int, device: torch.device) -> torch.Tensor:
        coords_y, coords_x = torch.meshgrid(
            torch.arange(ht, device=device, dtype=torch.float32),
            torch.arange(wd, device=device, dtype=torch.float32),
            indexing="ij",
        )
        coords = torch.stack([coords_x, coords_y], dim=0)  # [2, H, W]
        return coords.unsqueeze(0).repeat(batch, 1, 1, 1)   # [B, 2, H, W]

    def _initialize_flow(self, img: torch.Tensor) -> tuple:
        N, _C, H, W = img.shape
        scale = self.corr_levels  # == 4
        coords0 = self._coords_grid(N, H // scale, W // scale, img.device)
        coords1 = coords0.clone()
        return coords0, coords1

    def _upsample_flow(self, flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        N, _, H, W = flow.shape
        mask = mask.view(N, 1, 9, 4, 4, H, W)
        mask = torch.softmax(mask, dim=2)
        up_flow = F.unfold(4 * flow, [3, 3], padding=1)
        up_flow = up_flow.view(N, 2, 9, 1, 1, H, W)
        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(N, 2, 4 * H, 4 * W)

    # -- forward -----------------------------------------------------------

    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        """Run optical flow inference.

        Parameters
        ----------
        image1, image2 : torch.Tensor
            Grayscale frames, shape ``[B, 1, H, W]``, values in ``[0, 1]``.

        Returns
        -------
        torch.Tensor
            Upsampled flow field, shape ``[B, 2, H, W]``.
        """
        # Feature extraction
        fmap1 = self.fnet(image1)
        fmap2 = self.fnet(image2)
        cmap1 = self.cnet(image1)

        # Build correlation volume
        corr_fn = CorrBlock(fmap1, fmap2, radius=self.corr_radius, num_levels=self.corr_levels)

        # Split context map into hidden state and context input
        net, inp = torch.split(cmap1, [self.hidden_dim2, self.context_dim2], dim=1)
        net = torch.tanh(net)
        inp = torch.relu(inp)

        coords0, coords1 = self._initialize_flow(image1)

        # Iterative GRU updates — no autocast, no variable-length list
        flow_up = torch.zeros_like(coords0)  # placeholder; overwritten every iter
        for _itr in range(self.iters):
            coords1 = coords1.detach()
            corr = corr_fn(coords1)
            flow = coords1 - coords0
            net, up_mask, delta_flow = self.update_block(net, inp, corr, flow)
            coords1 = coords1 + delta_flow
            flow_up = self._upsample_flow(coords1 - coords0, up_mask)

        return flow_up


# ═══════════════════════════════════════════════════════════════════════════
# Export routine
# ═══════════════════════════════════════════════════════════════════════════
def _load_original_model(ckpt_path: str, iters: int, device: torch.device) -> LRAFT_JIT_Wrapper:
    """Instantiate the original LRAFT_ST, load weights, and wrap for JIT."""
    # Build a minimal args namespace with defaults expected by LRAFT_ST.__init__
    fake_args = SimpleNamespace(
        channel_threshold=True,
        test=1,
        amp=False,
        iters=iters,
    )
    model = LRAFT_ST(fake_args)

    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    wrapper = LRAFT_JIT_Wrapper(model, iters=iters)
    wrapper.to(device)
    wrapper.eval()
    return wrapper


def export(
    ckpt_path: str,
    output_path: str,
    iters: int = 12,
    dummy_h: int = 256,
    dummy_w: int = 256,
    device_str: str = "cpu",
) -> Path:
    """Trace and save the wrapped model as TorchScript.

    Parameters
    ----------
    ckpt_path : str
        Path to the LRAFT-ST checkpoint ``.tar`` file.
    output_path : str
        Destination ``.pt`` file for the exported TorchScript model.
    iters : int
        Number of GRU update iterations to bake in (default: 12).
    dummy_h, dummy_w : int
        Spatial size of the dummy inputs used for tracing.
    device_str : str
        ``"cpu"`` or ``"cuda"`` — device to run the trace on.

    Returns
    -------
    pathlib.Path
        Absolute path to the saved ``.pt`` file.
    """
    device = torch.device(device_str)
    wrapper = _load_original_model(ckpt_path, iters, device)

    # Dummy inputs: two single-channel grayscale images
    dummy1 = torch.randn(1, 1, dummy_h, dummy_w, device=device)
    dummy2 = torch.randn(1, 1, dummy_h, dummy_w, device=device)

    print(f"[export] Tracing with dummy shape ({1}, {1}, {dummy_h}, {dummy_w}) on {device} …")
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (dummy1, dummy2))

    out = Path(output_path).resolve()
    traced.save(str(out))
    print(f"[export] Saved TorchScript model → {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    return out


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════
def _parse_cli() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export LRAFT-ST to TorchScript via JIT tracing")
    p.add_argument(
        "--ckpt",
        default=str(_PROJECT_ROOT / "precomputed_ckpts" / "LRAFT-ST_KD_Lh_Ls_Lf-Dataset2" / "ckpt.tar"),
        help="Path to LRAFT-ST checkpoint .tar file (default: best distilled Dataset-2 weights)",
    )
    p.add_argument(
        "--output", "-o",
        default=str(_PROJECT_ROOT / "lraft_st_default_jit.pt"),
        help="Output TorchScript .pt file (default: ./lraft_st_default_jit.pt)",
    )
    p.add_argument("--iters", type=int, default=12, help="Number of GRU iterations (default: 12)")
    p.add_argument("--height", type=int, default=256, help="Dummy input height (default: 256)")
    p.add_argument("--width", type=int, default=256, help="Dummy input width (default: 256)")
    p.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to trace on (default: cpu)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_cli()
    export(
        ckpt_path=args.ckpt,
        output_path=args.output,
        iters=args.iters,
        dummy_h=args.height,
        dummy_w=args.width,
        device_str=args.device,
    )
