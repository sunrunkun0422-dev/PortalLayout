import pytest
import torch
import torch.nn.functional as F

from portallayout.opening_benchmark.deterministic_interpolation import horizontal_bilinear


@pytest.mark.parametrize("base_width", [32, 64, 128, 256])
def test_horizontal_interpolation_matches_original_forward_and_gradient(base_width):
    torch.manual_seed(123)
    width = base_width + 2
    output_width = 256 + 2 * (256 // base_width)
    original = torch.randn(1, 3, 2, width, dtype=torch.float64, requires_grad=True)
    replacement = original.detach().clone().requires_grad_(True)
    expected = F.interpolate(original, size=(2, output_width), mode="bilinear", align_corners=False)
    actual = horizontal_bilinear(replacement, output_width)
    gradient = torch.randn_like(expected)
    expected.backward(gradient)
    actual.backward(gradient)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(replacement.grad, original.grad, rtol=1e-12, atol=1e-12)
