import torch
import torch.nn as nn


class Time2Vec(nn.Module):
    """
    Minimal time2vec: map scalar time t -> [sin(k*w*t), cos(k*w*t)] for k=1..H.
    Returns (..., 2*H) features.
    """

    def __init__(
        self, num_harmonics: int = 2, base_period: float = 1.0, trainable: bool = False
    ):
        super().__init__()
        if num_harmonics < 1:
            raise ValueError("num_harmonics must be >= 1")
        H = num_harmonics
        w = (
            2
            * torch.pi
            / base_period
            * torch.arange(1, H + 1, dtype=torch.get_default_dtype())
        )  # (H,)
        b = torch.stack(
            [torch.full((H,), -torch.pi / 2), torch.zeros(H)]
        ).flatten()  # (2H,) for sin/cos trick

        if trainable:
            self.w = nn.Parameter(w)  # (H,)
            self.b = nn.Parameter(b)  # (2H,)
        else:
            self.register_buffer("w", w)  # (H,)
            self.register_buffer("b", b)  # (2H,)

        self.H = H

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: (...,1) time values.
        returns: (..., 2*H) with [sin(k*w*t), cos(k*w*t)] concatenated.
        """
        if t.size(-1) != 1:
            t = t.unsqueeze(-1)  # (...,1)

        # angles: (..., H)
        angles = t * self.w  # broadcast: (...,1) * (H,) -> (..., H)
        s = torch.sin(angles)  # (..., H)
        c = torch.cos(angles)  # (..., H)
        return torch.cat([s, c], dim=-1)  # (..., 2H)


class ContextNet(nn.Module):
    """
    Context network for RealNVP model.

    This network processes context information with separate handling for class and non-class features.
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        num_classes,
        multiplier=8,
        dropout_classes=0.0,
        context_date_period=None,
        num_harmonics=2,
    ):
        """
        Initialize the ContextNet.

        Args:
            input_dim (int): Input dimension
            output_dim (int): Output dimension
            num_classes (int): Number of classes
            multiplier (int): Multiplier for hidden dimensions
            dropout_classes (float): Dropout rate for class features
        """
        super().__init__()

        self.multiplier = multiplier

        self.time_dim_input = 1 if context_date_period is not None else 0
        self.time_dim = 2 * num_harmonics if context_date_period is not None else 0
        self.class_dim = num_classes
        self.other_dim = input_dim - self.class_dim - self.time_dim_input

        self.total_dim = self.class_dim + self.other_dim + self.time_dim

        if self.time_dim > 0:
            self.time2vec = nn.Sequential(
                Time2Vec(num_harmonics, context_date_period),
                nn.Linear(self.time_dim, self.multiplier * self.total_dim),
                nn.ReLU(),
            )

        self.num_classes = num_classes
        self.class_net = nn.Sequential(
            nn.Linear(num_classes, self.multiplier * self.total_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_classes),
        )

        self.not_class_net = nn.Sequential(
            nn.Linear(self.other_dim, self.multiplier * self.total_dim),
            nn.ReLU(),
        )

        self.net = nn.Sequential(
            nn.Linear(
                self.multiplier * self.total_dim, self.multiplier * self.total_dim
            ),
            nn.ReLU(),
            nn.Linear(self.multiplier * self.total_dim, output_dim),
        )

        self.output_dim = output_dim

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor

        Returns:
            torch.Tensor: Output tensor
        """
        class_output = self.class_net(
            x[:, self.time_dim_input : self.time_dim_input + self.num_classes]
        )
        not_class_output = self.not_class_net(
            x[:, self.time_dim_input + self.num_classes :]
        )

        if self.time_dim > 0:
            time_output = self.time2vec(x[:, : self.time_dim_input])
            return self.net(class_output + not_class_output + time_output)
        else:
            # Skip adding zeros - just add class and not_class outputs
            return self.net(class_output + not_class_output)
