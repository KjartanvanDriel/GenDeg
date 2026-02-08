import torch
import torch.nn as nn
import torch.distributions as D
from generalized_degrees.gamma_degree.layers.truncated_gaussian import (
    TruncatedStandardNormalBall,
)


def softplus(x):
    # Numerically stable softplus without boolean indexing
    # For x >= 20, softplus(x) ≈ x; for x < 20, compute log(1 + exp(x))
    return torch.where(x < 20, torch.log1p(torch.exp(x.clamp(max=20))), x)


def log_softplus_derivative(x):
    # derivative of softplus is sigmoid, so log of derivative is log_sigmoid
    # log(sigmoid(x)) = x - softplus(x)
    return x - softplus(x)


def softplus_inverse(x):
    # Numerically stable softplus inverse without boolean indexing
    # softplus_inverse(x) = log(exp(x) - 1)
    # For x >= 20, this ≈ x; for x < 20, compute explicitly
    return torch.where(x < 20, torch.log(torch.expm1(x.clamp(max=20)).clamp(min=1e-8)), x)


def log_softplus_inverse_derivative(x):
    return x - softplus_inverse(x)


class ActivationFunction(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


activation_function = nn.ReLU()


class RealNVPCoupling(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features,
        mask_config,
        context_features=None,
        n_hidden_layers=2,
        dropout=0.1,
    ):
        super().__init__()
        # Store mask config to compute mask on-the-fly (reduces buffer count)
        self.in_features = in_features
        self.mask_config = mask_config

        # Neural network for scale and shift
        layers = []
        # Input size is number of masked dimensions plus context if provided
        in_dim = in_features + (context_features or 0)
        for _ in range(n_hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_features))
            layers.append(activation_function)
            layers.append(nn.Dropout(p=dropout))
            in_dim = hidden_features

        layers.append(nn.Linear(in_dim, 2 * in_features))
        self.net = nn.Sequential(*layers)

    def _get_mask(self, x):
        """Compute mask on-the-fly to reduce buffer count for torch.compile"""
        dim = self.in_features
        if self.mask_config == "alternate_top":
            # 1s in top half, 0s in bottom half
            mask = torch.cat([
                torch.ones(dim // 2, device=x.device, dtype=x.dtype),
                torch.zeros(dim - dim // 2, device=x.device, dtype=x.dtype)
            ])
        elif self.mask_config == "alternate_bottom":
            # 0s in top half, 1s in bottom half
            mask = torch.cat([
                torch.zeros(dim // 2, device=x.device, dtype=x.dtype),
                torch.ones(dim - dim // 2, device=x.device, dtype=x.dtype)
            ])
        elif self.mask_config == "checkerboard":
            # Alternating 1s and 0s
            mask = torch.zeros(dim, device=x.device, dtype=x.dtype)
            mask[::2] = 1
        return mask

    def forward(self, x, context=None):
        # Forward: x -> z
        mask = self._get_mask(x)
        masked_inputs = x * mask
        if context is not None:
            net_input = torch.cat([masked_inputs, context], dim=-1)
        else:
            net_input = masked_inputs
        net_out = self.net(net_input)
        shift, log_scale = net_out.chunk(2, dim=-1)

        # Scale activation - tanh for stability
        log_scale = torch.tanh(log_scale)

        # Mask outputs (only transform subset of dimensions)
        inv_mask = 1 - mask
        log_scale = log_scale * inv_mask
        shift = shift * inv_mask

        # Transform: z = x * exp(s) + t
        z = x * torch.exp(log_scale) + shift

        # Log determinant: sum(log|exp(s)|) = sum(s)
        log_det = torch.sum(log_scale * inv_mask, dim=-1)

        return z, log_det

    def inverse(self, z, context=None):
        # Inverse: z -> x
        mask = self._get_mask(z)
        masked_inputs = z * mask

        if context is not None:
            net_input = torch.cat([masked_inputs, context], dim=-1)
        else:
            net_input = masked_inputs
        net_out = self.net(net_input)
        shift, log_scale = net_out.chunk(2, dim=-1)

        # Scale activation - tanh for stability
        log_scale = torch.tanh(log_scale)

        # Mask outputs
        inv_mask = 1 - mask
        log_scale = log_scale * inv_mask
        shift = shift * inv_mask

        # Inverse transform: x = (z - t) * exp(-s)
        x = (z - shift) * torch.exp(-log_scale)

        # Log determinant should be the same as forward
        log_det = torch.sum(log_scale * inv_mask, dim=-1)

        return x, log_det


class BatchNorm(nn.Module):
    def __init__(self, features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.momentum = momentum
        self.eps = eps

        # Initialize log_gamma close to zero for stable start
        self.log_gamma = nn.Parameter(torch.zeros(features))
        self.beta = nn.Parameter(torch.zeros(features))

        # Initialize running stats
        self.register_buffer("running_mean", torch.zeros(features))
        self.register_buffer("running_var", torch.ones(features))

        # Optional: Initialize with slightly smaller variance
        with torch.no_grad():
            self.log_gamma.data.uniform_(-0.1, 0.1)

    def forward(self, x):
        if self.training:
            mean = x.mean(0)
            var = x.var(0, unbiased=False)

            # Update running stats
            #self.running_mean.mul_(1 - self.momentum).add_(mean * self.momentum)
            #self.running_var.mul_(1 - self.momentum).add_(var * self.momentum)
            with torch.no_grad():
                self.running_mean.mul_(1 - self.momentum).add_(mean.detach() * self.momentum)
                self.running_var.mul_(1 - self.momentum).add_(var.detach() * self.momentum)
        else:
            mean = self.running_mean
            var = self.running_var

        # Normalize and transform
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        y = torch.exp(self.log_gamma) * x_norm + self.beta

        # Log determinant - use expand instead of allocating new tensor
        log_det_scalar = torch.sum(self.log_gamma - 0.5 * torch.log(var + self.eps))
        log_det = log_det_scalar.expand(x.shape[0])

        return y, log_det

    def inverse(self, y):
        # Inverse transform
        x_norm = (y - self.beta) / torch.exp(self.log_gamma)
        x = x_norm * torch.sqrt(self.running_var + self.eps) + self.running_mean

        # Log determinant of inverse transformation - use expand instead of allocating new tensor
        log_det_scalar = torch.sum(self.log_gamma - 0.5 * torch.log(self.running_var + self.eps))
        log_det = log_det_scalar.expand(y.shape[0])

        return x, log_det


class logit_head(nn.Module):
    def __init__(self, in_features, epsilon=1e-6, batch_norm=None, mask=None, device=None):
        super().__init__()
        self.register_buffer("epsilon", torch.tensor(epsilon, device=device, dtype=torch.float32))
        self.in_features = in_features
        self.batch_norm = batch_norm

        # Convert mask to tensor if needed
        if mask is None:
            mask = torch.ones(in_features, dtype=torch.bool)
        elif not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.bool)

        # Precompute permutation for contiguous memory access
        # Reorder so masked (True) values come first, then unmasked (False)
        perm = torch.argsort(~mask)  # False (0) sorts before True (1), so ~mask puts True first
        inv_perm = torch.argsort(perm)

        self.register_buffer("perm", perm)
        self.register_buffer("inv_perm", inv_perm)
        self.n_masked = mask.sum().item()
        self.n_unmasked = in_features - self.n_masked

    def forward(self, x):
        log_det = 0

        if self.n_unmasked > 0:
            # Reorder columns: masked first, then unmasked
            x_reordered = x[:, self.perm]
            x_masked = x_reordered[:, :self.n_masked]
            x_unmasked = x_reordered[:, self.n_masked:]

            # Handle masked values (logistic transform)
            x_masked = self.epsilon + x_masked * (1 - 2 * self.epsilon)
            log_det = log_det - torch.sum(
                torch.log(x_masked)
                + torch.log(1 - x_masked)
                - torch.log(1 - 2 * self.epsilon),
                dim=-1,
            )
            x_masked = torch.logit(x_masked)

            # Handle unmasked values (softplus transform)
            x_unmasked = x_unmasked + self.epsilon
            log_det = log_det + torch.sum(
                log_softplus_inverse_derivative(x_unmasked), dim=-1
            )
            x_unmasked = softplus_inverse(x_unmasked)

            # Concat and restore original order
            x = torch.cat([x_masked, x_unmasked], dim=1)[:, self.inv_perm]
        else:
            # All values are masked - apply logistic transform to all
            x = self.epsilon + x * (1 - 2 * self.epsilon)
            log_det = log_det - torch.sum(
                torch.log(x) + torch.log(1 - x) - torch.log(1 - 2 * self.epsilon),
                dim=-1,
            )
            x = torch.logit(x)

        if self.batch_norm:
            x, ldj = self.batch_norm(x)
            log_det = log_det + ldj

        return x, log_det

    def inverse(self, z):
        log_det = 0

        if self.batch_norm:
            z, ldj = self.batch_norm.inverse(z)
            log_det = log_det + ldj

        if self.n_unmasked > 0:
            # Reorder columns: masked first, then unmasked
            z_reordered = z[:, self.perm]
            z_masked = z_reordered[:, :self.n_masked]
            z_unmasked = z_reordered[:, self.n_masked:]

            # Handle masked values (inverse logistic)
            z_masked = torch.sigmoid(z_masked)
            z_masked = z_masked.clamp(min=self.epsilon, max=1 - self.epsilon)
            log_det = log_det - torch.sum(
                torch.log(z_masked)
                + torch.log(1 - z_masked)
                - torch.log(1 - 2 * self.epsilon),
                dim=-1,
            )
            z_masked = (z_masked - self.epsilon) / (1 - 2 * self.epsilon)

            # Handle unmasked values (inverse softplus)
            z_unmasked = softplus(z_unmasked).clamp(min=self.epsilon)
            log_det = log_det + torch.sum(
                log_softplus_inverse_derivative(z_unmasked), dim=-1
            )
            z_unmasked = z_unmasked - self.epsilon

            # Concat and restore original order
            z = torch.cat([z_masked, z_unmasked], dim=1)[:, self.inv_perm]
        else:
            # All values are masked - apply inverse logistic to all
            z = torch.sigmoid(z)
            z = z.clamp(min=self.epsilon, max=1 - self.epsilon)
            log_det = log_det - torch.sum(
                torch.log(z) + torch.log(1 - z) - torch.log(1 - 2 * self.epsilon),
                dim=-1,
            )
            z = (z - self.epsilon) / (1 - 2 * self.epsilon)

        return z, log_det


class JointDistribution(D.Distribution):
    def __init__(self, normal_dist, exponential):
        super().__init__(validate_args=False)
        self.normal_dist = normal_dist
        self.exponential = exponential

    def log_prob(self, value):
        normal_log_prob = self.normal_dist.log_prob(value[..., :-1])
        exp_log_prob = self.exponential.log_prob(softplus(value[..., -1]))
        log_softplus_derivative_log_prob = log_softplus_derivative(value[..., -1])
        return normal_log_prob + exp_log_prob + log_softplus_derivative_log_prob

        # The normal is tricky as it does not have a domain of -inf to inf

    def sample(self, sample_shape=torch.Size()):
        normal_samples = self.normal_dist.sample(sample_shape)
        exp_samples = softplus_inverse(
            self.exponential.sample(sample_shape).unsqueeze(-1)
        )
        return torch.cat([normal_samples, exp_samples], dim=-1)


class RealNVP(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features,
        num_flows=5,
        context_features=None,
        context_net=None,
        n_hidden_layers=2,
        dropout=0.1,
        epsilon=1e-6,
        logistic=False,
        logistic_epsilon=1e-6,
        logistic_mask=None,
        batch_norm=True,
    ):
        super().__init__()
        self.in_features = in_features
        self.context_features = context_features
        self.epsilon = epsilon

        self.logistic = logistic
        self.logistic_epsilon = logistic_epsilon
        if logistic_mask is not None:
            logistic_mask = torch.as_tensor(logistic_mask, dtype=torch.bool)
        else:
            logistic_mask = torch.ones(in_features, dtype=torch.bool)

        self.register_buffer("logistic_mask", logistic_mask)

        # Create alternating coupling layers
        flows = []
        batch_norms = []

        for i in range(num_flows):
            # Alternate between different mask configurations
            if i % 2 == 0:
                mask_config = "alternate_top"
            else:
                mask_config = "alternate_bottom"

            flows.append(
                RealNVPCoupling(
                    in_features,
                    hidden_features,
                    mask_config,
                    context_features if context_net is None else context_net.output_dim,
                    n_hidden_layers,
                    dropout,
                )
            )
            if batch_norm:
                batch_norms.append(BatchNorm(in_features))
            else:
                batch_norms.append(None)

        self.flows = nn.ModuleList(flows)
        self.batch_norms = nn.ModuleList(batch_norms)

        if logistic:
            self.logit_head = logit_head(
                in_features,
                logistic_epsilon,
                batch_norm=BatchNorm(in_features),
                mask=logistic_mask,
            )

        # Base distribution parameters can be functions of context
        if context_features is not None:
            if context_net is None:
                self.context_net = nn.Identity()
            else:
                self.context_net = context_net

        self.register_buffer("loc", torch.zeros(in_features))
        self.register_buffer("scale", torch.ones(in_features))


        self.init_weights()

    def get_base_dist(self, context=None, sample=False):
        # Use Independent(Normal) instead of MultivariateNormal to avoid
        # linalg_solve_triangular which breaks torch.compile on MPS
        return D.Independent(D.Normal(self.loc, self.scale), 1)

    def forward(self, x, context=None, head=True):
        # Forward: x -> z (data space to latent space transformation)
        log_det = 0

        if self.logistic and head:
            x, ldj = self.logit_head(x)
            log_det += ldj

        # Compute context embedding once, reuse for all flows
        context_embedding = self.context_net(context) if self.context_features is not None else None

        for flow, batch_norm in zip(self.flows, self.batch_norms):
            x, ldj = flow(x, context_embedding)
            log_det += ldj
            if batch_norm:
                x, ldj = batch_norm(x)
                log_det += ldj

        return x, log_det

    def inverse(self, z, context=None, head=True):
        # Inverse: z -> x (latent space to data space transformation)
        log_det = 0

        # Compute context embedding once, reuse for all flows
        context_embedding = self.context_net(context) if self.context_features is not None else None

        # Apply transforms in reverse order
        for flow, batch_norm in reversed(list(zip(self.flows, self.batch_norms))):
            if batch_norm:
                z, ldj = batch_norm.inverse(z)
                log_det += ldj

            z, ldj = flow.inverse(z, context_embedding)
            log_det += ldj

        if self.logistic and head:
            z, ldj = self.logit_head.inverse(z)
            log_det += ldj

        return z, log_det

    def sample(self, n_samples, context=None, head=True, return_log_prob=False):
        base_dist = self.get_base_dist(sample=True)
        z = base_dist.sample((n_samples,))

        x, log_det = self.inverse(z, context, head)

        return (x, log_det) if return_log_prob else x

    def log_prob(self, x, context=None, head=True):
        z, log_det = self.forward(x, context, head)
        base_dist = self.get_base_dist()
        log_prob_z = base_dist.log_prob(z)

        return log_prob_z + log_det

    def init_weights(self):

        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param, gain=1.0)
                # Initialize last layer of coupling networks close to identity
                if "net" in name and param.shape[0] == param.shape[1] * 2:
                    nn.init.zeros_(param)
            elif "bias" in name:
                nn.init.zeros_(param)


def init_weights(module):
    if isinstance(module, nn.Linear):
        # Scale down the weights for more stable training
        nn.init.xavier_uniform_(module.weight, gain=1.0)
        # Initialize the last layer of each coupling network close to identity
        if module.out_features == module.in_features * 2:  # Last layer of coupling
            # nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        elif module.bias is not None:
            nn.init.zeros_(module.bias)
