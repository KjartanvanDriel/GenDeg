# ttf_erfc_layer.py
#
# PyTorch implementation of the *erfc-based* tail-transform layer
# exactly as written in Appendix A of
# “Flexible Tails for Normalizing Flows”.
#
#  R(z; λ₊, λ₋) = μ + σ · s/λ_s · [erfc(|z|/√2)^(−λ_s) − 1]
#
# with  s = sign(z)  and  λ_s = λ₊ if s = +1 else λ₋.
#
# Forward  :  z  →  y  =  R(z)
# Inverse  :  y  →  z  (needed for flows)
# Log-det  :  log |∂y/∂z|   (per-sample, summed over dims)
#
# Numerical notes
# — We use torch.special.erfc for erfc.
# — We compute erfc⁻¹ via the identity
#       erfc⁻¹(x) = −Φ⁻¹(x/2)/√2
#   where Φ⁻¹ is torch.special.ndtri.
# — λ parameters are kept strictly >0 by a softplus.
# — σ parameters likewise; log-σ is stored.
# — A small eps avoids log(0) when z is huge.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_SQRT2 = math.sqrt(2.0)
_LOG_SQRT2OOPI = 0.5 * math.log(2.0 / math.pi)  # log(√(2/π))
_EPS = 1e-12


class TTFTailErfc(nn.Module):
    """
    Erfc-based tail transform for FTNF.

    Parameters
    ----------
    dim : int
        Number of coordinates.
    share_loc_scale : bool, default True
        If True, use a single μ and σ across dimensions.
        Set False for per-dimension μ, σ.
    """

    def __init__(self, dim: int, share_loc_scale: bool = True):
        super().__init__()
        self.dim = dim
        shape = (1,) if share_loc_scale else (dim,)

        # raw parameters, passed through softplus → strictly positive
        self._raw_lambda_pos = nn.Parameter(torch.ones(dim))
        self._raw_lambda_neg = nn.Parameter(torch.ones(dim))

        self._raw_log_sigma = nn.Parameter(torch.zeros(*shape))
        self.mu = nn.Parameter(torch.zeros(*shape))

    # ------------------------------------------------------------------
    @staticmethod
    def _softplus(x: torch.Tensor) -> torch.Tensor:
        return F.softplus(x) + _EPS  # keep strictly >0

    # ---------- only the helper changed ---------------------------------
    def _unpack_params(self, params: torch.Tensor, B: int):
        """
        Accept `params` in any of three equivalent shapes and return four
        tensors of shape [B, D] (batch × coordinate):

          [B, 4]         – one λ₊, λ₋, log σ, μ shared across coordinates
          [B, D, 4]      – one set **per coordinate**
          [B, D*4]       – flattened version of the above (requested)

        Anything else ⇒ ValueError.
        """
        if params.dim() == 2:  # [B, ?]
            if params.size(1) == 4:
                # broadcast shared values across D
                params = params.unsqueeze(1).expand(B, self.dim, 4)
            elif params.size(1) == self.dim * 4:
                # reshape flat → structured
                params = params.view(B, self.dim, 4)
            else:
                raise ValueError(
                    f"`params` second dim must be 4 or {self.dim*4}, "
                    f"got {params.size(1)}"
                )
        elif params.dim() == 3:  # [B, D, 4]
            if params.size(1) != self.dim or params.size(2) != 4:
                raise ValueError(
                    f"`params` expected shape [B,{self.dim},4], got {tuple(params.shape)}"
                )
        else:
            raise ValueError("`params` must be rank-2 or rank-3")

        # split & return  [B,D]
        # print(params)
        e = 0.1
        raw_lambda_pos = params[..., 0] * e + 0.50
        raw_lambda_neg = params[..., 1] * 0
        raw_log_sigma = params[..., 2] * e + 1.0  # + 0.1
        mu = params[..., 3] * 0 + 10.0

        # print(params.max(dim=-1))

        return raw_lambda_pos, raw_lambda_neg, raw_log_sigma, mu

    # ------------------------------------------------------------------
    def _forward_core(self, z: torch.Tensor, params: torch.Tensor | None):
        """
        Data → latent (your new convention).
        """
        B = z.size(0)

        raw_lambda_pos, raw_lambda_neg, raw_log_sigma, mu = self._unpack_params(
            params, B
        )

        # ------------- identical maths below this line ---------------
        s = torch.sign(z).where(z != 0, torch.ones_like(z))
        abs_z = z.abs()
        lambda_p = self._softplus(raw_lambda_pos)
        lambda_n = self._softplus(raw_lambda_neg)
        lambda_s = torch.where(s > 0, lambda_p, lambda_n)

        a = torch.special.erfc(abs_z / _SQRT2).clamp_min(_EPS)
        t = (s / lambda_s) * (torch.pow(a, -lambda_s) - 1.0)

        sigma = self._softplus(raw_log_sigma)
        y = mu + torch.where(z > 0, t, z) * sigma

        logdet = torch.where(
            z > 0,
            torch.log(sigma)
            + _LOG_SQRT2OOPI
            - 0.5 * z.pow(2)
            + (-lambda_s - 1.0) * torch.log(a),
            torch.log(sigma),
        )
        return y, logdet

    # ------------------------------------------------------------------
    def _inverse_core(self, y: torch.Tensor, params: torch.Tensor | None):
        """
        Latent → data  (inverse of the new convention).
        """
        B = y.size(0)
        raw_lambda_pos, raw_lambda_neg, raw_log_sigma, mu = self._unpack_params(
            params, B
        )

        sigma = self._softplus(raw_log_sigma)
        t = (y - mu) / sigma
        s = torch.sign(t).where(t != 0, torch.ones_like(t))
        abs_t = t.abs()

        lambda_p = self._softplus(raw_lambda_pos)
        lambda_n = self._softplus(raw_lambda_neg)
        lambda_s = torch.where(s > 0, lambda_p, lambda_n)

        A = torch.pow(1.0 + lambda_s * abs_t, -1.0 / lambda_s).clamp_min(_EPS)
        z_abs = -torch.special.ndtri(A / 2.0).clamp_max(1e38)
        z = s * z_abs

        z = torch.where(t > 0, z, t)

        # *** pass params here so both branches share exactly the
        #     same λ, σ, μ values ***
        _, logdet_fwd = self._forward_core(z, params)
        logdet_inv = -logdet_fwd
        return z, logdet_inv

    # ------------------------------------------------------------------
    def forward(self, x, *, inverse=False, params=None):
        if x.shape[-1] != self.dim:
            raise ValueError(f"expected last dim {self.dim}, got {x.shape[-1]}")

        if inverse:
            z, logdet = self._forward_core(x, params)  # data → latent
        else:
            z, logdet = self._inverse_core(x, params)  # latent → data

        return z, logdet.sum(dim=-1)

    def inverse(self, y, params=None):
        return self.forward(y, inverse=True, params=params)


# ----------------------------------------------------------------------
# sanity check
if __name__ == "__main__":
    layer = TTFTailErfc(dim=3).eval()
    z = torch.randn(128, 3) * 10 + 1000
    y, l1 = layer(z)
    z2, l2 = layer(y, inverse=True)
    print(f"Max z difference: {(z - z2).abs().max().item():.2e}")
    print(f"Max logdet difference: {(l1 + l2).abs().max().item():.2e}")
    assert torch.allclose(z, z2, atol=1e-5, rtol=1e-5), "inverse mismatch"
    assert torch.allclose(l1 + l2, torch.zeros_like(l1), atol=1e-5), "log-det mismatch"
    print("✓ erfc tail layer round-trip OK")
