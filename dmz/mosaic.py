"""Bayer mosaic helpers + classical baselines.

Pattern is Gharbi's (demosaicnet) GRBG:
    G R
    B G
Raw images are (B,1,H,W) in [0,1]; H and W must be even.
"""
import torch
import torch.nn.functional as F

# Packed (pixel_unshuffle) channel k = 2*i + j -> colour index.
# Colour indices are 0=R, 1=G, and 2=B.
PACK_COLOR: list[int] = [1, 0, 2, 1]


def bayer_mask(
    h: int,
    w: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create an RGB mask for the project's GRBG Bayer pattern.

    Args:
        h: Image height in pixels.
        w: Image width in pixels.
        device: Device on which to allocate the mask.
        dtype: Data type of the returned mask.

    Returns:
        A tensor with shape ``(3, h, w)``. At each pixel, exactly one RGB
        channel contains ``1`` and the other channels contain ``0``.
    """
    m = torch.zeros(3, h, w, device=device, dtype=dtype)
    m[1, 0::2, 0::2] = 1
    m[0, 0::2, 1::2] = 1
    m[2, 1::2, 0::2] = 1
    m[1, 1::2, 1::2] = 1
    return m


def rgb_to_raw(rgb: torch.Tensor) -> torch.Tensor:
    """Extract a single-channel GRBG Bayer image from an RGB image.

    Args:
        rgb: RGB tensor with shape ``(B, 3, H, W)``.

    Returns:
        Bayer raw tensor with shape ``(B, 1, H, W)``. At each spatial
        location, only the sensor's corresponding colour sample is retained.
    """
    m = bayer_mask(rgb.shape[-2], rgb.shape[-1], rgb.device, rgb.dtype)
    return (rgb * m).sum(1, keepdim=True)


def raw_to_mosaic3(raw: torch.Tensor) -> torch.Tensor:
    """Convert single-channel Bayer data to demosaicnet's input format.

    The project uses the GRBG Bayer pattern. Each pixel is copied into the
    corresponding RGB channel while the other two channels are set to zero:

        G R
        B G

    Args:
        raw: Bayer image tensor with shape ``(B, 1, H, W)`` and values usually
            normalized to ``[0, 1]``. ``H`` and ``W`` must be even. The tensor's
            device and dtype are preserved.

    Returns:
        A masked RGB mosaic with shape ``(B, 3, H, W)``. Channel ``0`` is red,
        channel ``1`` is green, and channel ``2`` is blue, matching the input
        format expected by ``demosaicnet.BayerDemosaick``.

    Raises:
        ValueError: If ``raw`` does not have shape ``(B, 1, H, W)`` or if its
            spatial dimensions are not even.
    """
    if raw.ndim != 4 or raw.shape[1] != 1:
        raise ValueError(
            f"Expected raw to have shape (B, 1, H, W), got {tuple(raw.shape)}"
        )
    if raw.shape[-2] % 2 != 0 or raw.shape[-1] % 2 != 0:
        raise ValueError("Bayer image height and width must be even")

    m = bayer_mask(raw.shape[-2], raw.shape[-1], raw.device, raw.dtype)
    return raw * m


def bilinear(raw: torch.Tensor) -> torch.Tensor:
    """Demosaic Bayer data using bilinear interpolation.

    Args:
        raw: GRBG Bayer tensor with shape ``(B, 1, H, W)``.

    Returns:
        Interpolated RGB tensor with shape ``(B, 3, H, W)``.
    """
    mos = raw_to_mosaic3(raw)
    kg = torch.tensor([[0, 1, 0], [1, 4, 1], [0, 1, 0]], dtype=raw.dtype, device=raw.device) / 4
    krb = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=raw.dtype, device=raw.device) / 4
    k = torch.stack([krb, kg, krb])[:, None]
    mos = F.pad(mos, (2, 2, 2, 2), mode="reflect")
    return F.conv2d(mos, k, groups=3)[..., 1:-1, 1:-1]


def malvar(raw: torch.Tensor) -> torch.Tensor:
    """Demosaic Bayer data with the Malvar-He-Cutler algorithm.

    This is the gradient-corrected linear demosaicking method described in
    Malvar, He, and Cutler, ICASSP 2004.

    Args:
        raw: GRBG Bayer tensor with shape ``(B, 1, H, W)``.

    Returns:
        Demosaiced RGB tensor with shape ``(B, 3, H, W)``.
    """
    d, dt = raw.device, raw.dtype
    kG = torch.tensor([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1],
                       [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]], dtype=dt, device=d) / 8
    kRow = torch.tensor([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1],
                         [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]], dtype=dt, device=d) / 8
    kCol = kRow.t()
    kDiag = torch.tensor([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5],
                          [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]], dtype=dt, device=d) / 8
    k = torch.stack([kG, kRow, kCol, kDiag])[:, None]
    rp = F.pad(raw, (2, 2, 2, 2), mode="reflect")
    g_, row, col, diag = F.conv2d(rp, k).unbind(1)
    x = raw[:, 0]
    out = torch.zeros(raw.shape[0], 3, *raw.shape[-2:], dtype=dt, device=d)
    R, G, B = out[:, 0], out[:, 1], out[:, 2]
    s = (slice(None),)
    # G at (0,0): R row / B col
    i = s + (slice(0, None, 2), slice(0, None, 2))
    G[i] = x[i]; R[i] = row[i]; B[i] = col[i]
    # R at (0,1)
    i = s + (slice(0, None, 2), slice(1, None, 2))
    R[i] = x[i]; G[i] = g_[i]; B[i] = diag[i]
    # B at (1,0)
    i = s + (slice(1, None, 2), slice(0, None, 2))
    B[i] = x[i]; G[i] = g_[i]; R[i] = diag[i]
    # G at (1,1): B row / R col
    i = s + (slice(1, None, 2), slice(1, None, 2))
    G[i] = x[i]; R[i] = col[i]; B[i] = row[i]
    return out


def packed_linear_kernel(
    fn: callable = bilinear,
) -> torch.Tensor:
    """Convert a linear demosaicker into a packed convolution kernel.

    The returned kernel represents a linear, period-2 demosaicker as a
    ``3x3`` convolution over four packed Bayer channels at half resolution.
    Its 12 output channels are the pixel-unshuffled representation of the
    three full-resolution RGB channels.

    This is used to initialize the student's linear skip branch so that it
    starts from bilinear demosaicking rather than from zero.

    Args:
        fn: Linear demosaicking function accepting ``(B, 1, H, W)`` and
            returning ``(B, 3, H, W)``. The default is :func:`bilinear`.

    Returns:
        A convolution kernel with shape ``(12, 4, 3, 3)``.
    """
    n = 16
    W = torch.zeros(12, 4, 3, 3)
    for k in range(4):
        i, j = divmod(k, 2)
        for dy in range(3):
            for dx in range(3):
                raw = torch.zeros(1, 1, n, n)
                # impulse at packed position (cy+dy-1, cx+dx-1) of channel k; read output at packed (cy,cx)
                cy = cx = n // 4
                raw[0, 0, 2 * (cy + dy - 1) + i, 2 * (cx + dx - 1) + j] = 1
                out = F.pixel_unshuffle(fn(raw), 2)  # (1,12,n/2,n/2)
                W[:, k, dy, dx] = out[0, :, cy, cx]
    return W
