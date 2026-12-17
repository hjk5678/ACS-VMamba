"""Check the locally compiled oflex kernel against PyTorch, including gradients."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def reference_scan(u, delta, A, B, C, D, delta_bias):
    """Small differentiable reference; only requires PyTorch."""
    batch, groups, state, length = B.shape
    channels = u.shape[1]
    delta = torch.nn.functional.softplus(delta + delta_bias[None, :, None])
    B = B.repeat_interleave(channels // groups, dim=1)
    C = C.repeat_interleave(channels // groups, dim=1)
    hidden = u.new_zeros(batch, channels, state)
    output = []
    for index in range(length):
        step = delta[:, :, index]
        hidden = torch.exp(step.unsqueeze(-1) * A) * hidden + (
            step * u[:, :, index]).unsqueeze(-1) * B[:, :, :, index]
        output.append((hidden * C[:, :, :, index]).sum(-1) + D * u[:, :, index])
    return torch.stack(output, dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-only", action="store_true",
                        help="Check the extension directly, without importing project model dependencies.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Run this check on the CUDA server.")
    if args.kernel_only:
        import selective_scan_cuda_oflex as kernel
    else:
        from vmamba import WITH_SELECTIVESCAN_OFLEX, _select_scan_backend, selective_scan_fn
        if not WITH_SELECTIVESCAN_OFLEX:
            raise SystemExit("Compile kernels/selective_scan to install selective_scan_cuda_oflex first.")
    torch.manual_seed(42)
    device = "cuda"
    # Two groups exercise the grouped B/C parameter layout used by the kernel.
    values = (
        torch.randn(2, 8, 17, device=device),
        0.1 * torch.randn(2, 8, 17, device=device),
        -torch.rand(8, 3, device=device),
        0.1 * torch.randn(2, 2, 3, 17, device=device),
        0.1 * torch.randn(2, 2, 3, 17, device=device),
        0.1 * torch.randn(8, device=device),
        0.1 * torch.randn(8, device=device),
    )
    probe = torch.randn_like(values[0])
    results = []
    if args.kernel_only:
        inputs = tuple(value.detach().clone().requires_grad_() for value in values)
        reference = reference_scan(*inputs)
        gradients = torch.autograd.grad((reference * probe).sum(), inputs)
        with torch.no_grad():
            output, state, *_ = kernel.fwd(*inputs, True, 1, True)
            actual_gradients = kernel.bwd(*inputs, probe.contiguous(), state, True, 1)
        results = [(output, actual_gradients), (reference.detach(), gradients)]
    else:
        # None must dispatch to oflex even when mamba-ssm is absent.
        assert _select_scan_backend(None, True) == "oflex"
        for backend in (None, "torch"):
            inputs = tuple(value.detach().clone().requires_grad_() for value in values)
            output = selective_scan_fn(*inputs, delta_softplus=True, oflex=True, backend=backend)
            gradients = torch.autograd.grad((output * probe).sum(), inputs)
            results.append((output.detach(), gradients))
    actual, reference = results
    torch.testing.assert_close(actual[0], reference[0], rtol=1e-3, atol=1e-4)
    if len(actual[1]) != len(reference[1]):
        raise RuntimeError("The CUDA kernel returned an unexpected number of input gradients.")
    for name, actual_grad, reference_grad in zip(
        ("u", "delta", "A", "B", "C", "D", "delta_bias"), actual[1], reference[1]
    ):
        torch.testing.assert_close(actual_grad, reference_grad, rtol=1e-3, atol=1e-4)
        print(f"gradient {name}: OK")
    print("oflex CUDA forward and backward match PyTorch." if args.kernel_only else
          "Auto backend: oflex; CUDA forward and backward match PyTorch.")


if __name__ == "__main__":
    main()
