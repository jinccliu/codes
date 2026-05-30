import torch
import torch.nn as nn

class SingleNeuronD(nn.Module):
    """Single Neuron Discriminator where D of x equals Sigmoid of wx plus b"""
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(1))
        self.b = nn.Parameter(torch.randn(1))

    def forward(self, x):
        # --- CODE START ---
        # TODO: Implement the linear transformation followed by a Sigmoid activation function.
        return torch.zeros_like(x)
        # --- CODE END ---

class DoubleNeuronD(nn.Module):
    """
    Two Layer Discriminator with 1 hidden neuron and 1 output neuron.
    This architecture explicitly defines weights and biases to showcase core matrix operations.
    """
    def __init__(self, input_dim=1):
        super().__init__()
        # Layer 1 parameters: map input dim to 1 hidden neuron
        self.w1 = nn.Parameter(torch.randn(input_dim, 1))
        self.b1 = nn.Parameter(torch.randn(1))
        
        # Layer 2 parameters: map 1 hidden neuron to 1 output neuron
        self.w2 = nn.Parameter(torch.randn(1, 1))
        self.b2 = nn.Parameter(torch.randn(1))

    def forward(self, x):
        # Shape adjustment for input tensor
        is_1d = (x.dim() == 1)
        if is_1d:
            x = x.unsqueeze(1)
            
        # --- CODE START ---
        # TODO: 1. Compute the linear transformation for Layer 1 using torch.matmul.
        # TODO: 2. Apply torch.sigmoid to the Layer 1 linear output as required by the homework.
        # BONUS: You can later try torch.relu instead of sigmoid here to explore the performance difference (provide result figures and analysis for the comparison on the report).

        # TODO: 3. Compute the linear transformation for Layer 2 on the activated hidden tensor.
        # TODO: 4. Apply the final torch.sigmoid to output the final classification probability.

        out = torch.zeros(*x.shape[:-1], 1)
        # --- CODE END ---
        
        if is_1d:
            out = out.squeeze(1)
        return out
