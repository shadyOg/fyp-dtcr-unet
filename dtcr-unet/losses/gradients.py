"""Image-gradient operator shared by the loss functions.

Several loss terms compare the *gradients* of two maps rather than the maps
themselves (the gradient constraint of L_LSF, Eq. 9, and L_grad of L_DTC,
Eq. 6). Matching gradients makes the two maps agree on where edges are, which
is what matters at a lesion boundary.
"""

from typing import Tuple

import torch
import torch.nn.functional as F

# 3x3 Sobel kernels, divided by 8 so that a unit step edge gives a gradient of
# about 0.5 instead of 4 and the gradient terms stay on the same scale as the
# intensity terms.
_SOBEL_X = ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))
_SOBEL_Y = ((-1.0, -2.0, -1.0), (0.0, 0.0, 0.0), (1.0, 2.0, 1.0))


def sobel_gradients(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Horizontal and vertical gradients of a single-channel map.

    Args:
        x: Tensor of shape (B, 1, H, W).

    Returns:
        (grad_x, grad_y), each (B, 1, H, W). Borders are handled by replicating
        the edge pixels, so the output keeps the input size and no artificial
        edge appears at the image border.
    """
    kx = torch.tensor(_SOBEL_X, dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 8.0
    ky = torch.tensor(_SOBEL_Y, dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 8.0
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return F.conv2d(padded, kx), F.conv2d(padded, ky)
