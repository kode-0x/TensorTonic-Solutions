import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    a = torch.sum(inputs * weights) + bias
    output = torch.tanh(a)

    delta = upstream_gradient * (1 - output ** 2)

    input_gradients = delta * weights
    weight_gradients = delta * inputs
    bias_gradient = delta

    return output, input_gradients, weight_gradients, bias_gradient