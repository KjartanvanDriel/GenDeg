import torch
from torch import nn


class Time2VecContext(nn.Module):
    def __init__(
        self,
        base_freq=2 * torch.pi,
        input_dim=1,
        hidden_layer_dim=128,
        num_harmonics=4,
        output_dim=None,
        dropout=0.0,
        indicator_func=None,
    ):
        """
        Time2Vec layer (non-linear only).

        Args:
            input_dim (int): Input dimension (e.g., 1 for scalar time).
            output_dim (int): Number of periodic features.
            dropout (float): Dropout rate.
        """
        super().__init__()
        self.output_dim = output_dim
        self.dropout = dropout
        self.indicator_func = indicator_func
        # Create harmonics: [1x, 2x, 3x, 4x, ...] of base frequency
        harmonics = torch.arange(1, num_harmonics + 1).repeat(2)
        self.register_buffer(
            "w_no_grad",
            torch.ones(1, num_harmonics * 2) * base_freq * harmonics[None, :],
        )
        self.register_buffer(
            "b_no_grad", torch.tensor([-torch.pi / 2, 0.0]).repeat(num_harmonics)
        )

        layer_dim = num_harmonics * 2 + input_dim - 1

        if indicator_func is not None:
            layer_dim += 1

        self.linear_1 = nn.Linear(layer_dim, hidden_layer_dim)
        # self.linear_2 = nn.Linear(128, 128)
        self.linear_2 = nn.Linear(hidden_layer_dim, output_dim)

        init_scale = 0.1
        # init the weights to be close to 0
        self.linear_1.weight.data.uniform_(-init_scale, init_scale)
        self.linear_1.bias.data.zero_()
        self.linear_2.weight.data.uniform_(-init_scale, init_scale)
        self.linear_2.bias.data.zero_()

        self.f = torch.sin  # Periodic activation function

    def forward(self, context):

        time_component = context[..., :1]
        other_components = context[..., 1:]

        # Periodic component using sine
        time_2vec = self.f(
            torch.matmul(time_component, self.w_no_grad) + self.b_no_grad
        )

        if self.indicator_func is not None:
            indicator = self.indicator_func(time_component)

        if self.indicator_func is not None:
            x = torch.cat([time_2vec, other_components, indicator], dim=-1)
        else:
            x = torch.cat([time_2vec, other_components], dim=-1)

        x = self.linear_1(x)
        x = torch.nn.functional.dropout(x, p=self.dropout, training=self.training)
        x = torch.nn.ReLU()(x)
        x = self.linear_2(x)
        x = torch.nn.functional.dropout(x, p=self.dropout, training=self.training)
        x = torch.nn.ReLU()(x)

        return x
