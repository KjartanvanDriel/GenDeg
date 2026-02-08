import math
import torch
from torch.distributions import constraints, Distribution


class TruncatedStandardNormalBall(Distribution):
    """
    X ~ N_d(0, I) truncated to the closed ball {x: ||x|| <= R}.

    - Exact, rejection-free sampling:
        r^2/2 ~ Gamma(k=d/2, theta=1) truncated to [0, R^2/2]
        direction ~ Uniform on S^{d-1}
        X = r * direction

    - log_prob(x) = -0.5*||x||^2 - (d/2)*log(2π) - log Z_d(R),   if ||x|| <= R
                    -inf                                          otherwise
      where Z_d(R) = P(d/2, R^2/2) is the regularized lower incomplete gamma.
    """

    arg_constraints = {"radius": constraints.positive}
    has_rsample = False  # pathwise reparam through truncation not provided

    def __init__(self, dim: int, radius, validate_args=None, device=None, dtype=None):
        if dim <= 0:
            raise ValueError("dim must be positive.")
        self.dim = int(dim)

        radius = torch.as_tensor(radius, device=device, dtype=dtype)
        self.radius = radius


        batch_shape = radius.shape
        event_shape = (self.dim,)
        super().__init__(
            batch_shape=batch_shape,
            event_shape=event_shape,
            validate_args=validate_args,
        )

        a = torch.as_tensor(self.dim / 2.0, dtype=radius.dtype, device=radius.device)
        x = 0.5 * radius.square()
        # Regularized lower incomplete gamma P(a, x)
        self._Z = torch.special.gammainc(a, x).clamp_min(torch.finfo(radius.dtype).tiny)
        self._logZ = self._Z.log()

        # Cache constants
        self._log_norm_const = -0.5 * self.dim * math.log(2.0 * math.pi)

    def _inv_reg_lower_gamma_on_(self, a, p, upper, iters=40):
        """
        Solve for y in [0, upper] such that P(a, y) = p using bisection.
        All inputs are broadcastable tensors.
        """
        lo = torch.zeros_like(p)
        hi = upper.clone()

        # Handle p=0 or p=F(upper) edge cases exactly
        p = p.clamp(0.0, 1.0)
        # For numerical safety when upper is very small:
        hi = torch.maximum(hi, torch.full_like(hi, torch.finfo(hi.dtype).tiny))

        for _ in range(iters):
            mid = (lo + hi) * 0.5
            val = torch.special.gammainc(a, mid)  # P(a, mid)
            go_left = val >= p
            hi = torch.where(go_left, mid, hi)
            lo = torch.where(go_left, lo, mid)
        return 0.5 * (lo + hi)

    def _sample_radius(self, sample_shape=torch.Size()):
        """
        Sample r with density proportional to r^{d-1} exp(-r^2/2) on [0, R].
        Achieved by sampling Y = r^2/2 ~ Gamma(a=dim/2, scale=1) truncated to [0, R^2/2].
        """
        a = torch.as_tensor(
            self.dim / 2.0, dtype=self.radius.dtype, device=self.radius.device
        )
        y_max = 0.5 * self.radius.square()
        F_max = torch.special.gammainc(a, y_max)  # in (0,1]
        # Draw U in [0,1], then target CDF value is U * F_max
        u = torch.rand(
            sample_shape + self.batch_shape,
            dtype=self.radius.dtype,
            device=self.radius.device,
        )
        target = u * F_max
        y = self._inv_reg_lower_gamma_on_(a, target, y_max)  # y in [0, y_max]
        r = torch.sqrt(2.0 * y)
        return r

    def sample(self, sample_shape=torch.Size()):
        # Direction: Gaussian -> normalize -> uniform on sphere
        v = torch.randn(
            sample_shape + self.batch_shape + self.event_shape,
            dtype=self.radius.dtype,
            device=self.radius.device,
        )
        v_norm = v.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(v.dtype).eps)
        direction = v / v_norm

        r = self._sample_radius(sample_shape)[..., None]  # shape (..., 1)
        return direction * r

    def log_prob(self, value):
        value = torch.as_tensor(
            value, dtype=self.radius.dtype, device=self.radius.device
        )
        if value.shape[-1] != self.dim:
            raise ValueError(
                f"Expected value[..., {self.dim}], got {tuple(value.shape)}"
            )

        sqnorm = (value**2).sum(dim=-1)
        inside = sqnorm <= self.radius.square() + 0.0  # include boundary

        base = self._log_norm_const - 0.5 * sqnorm - self._logZ
        minus_inf = torch.full_like(base, -float("inf"))
        return torch.where(inside, base, minus_inf)

    @property
    def mean(self):
        # Symmetry ⇒ 0
        return torch.zeros(
            self.batch_shape + self.event_shape,
            dtype=self.radius.dtype,
            device=self.radius.device,
        )

    def entropy(self):
        # No simple closed form in general; could Monte Carlo estimate if needed.
        raise NotImplementedError("Entropy for truncated Gaussian is not provided.")


# -----------------------
# Example usage
# -----------------------
if __name__ == "__main__":
    d = 50
    R = 7.0
    dist = TruncatedStandardNormalBall(dim=d, radius=R)

    x = dist.sample((10_000,))  # [10000, d]
    # sanity checks
    assert (x.norm(dim=-1) <= R + 1e-6).all()
    lp = dist.log_prob(x)  # finite
    print(x.shape, lp.shape)
