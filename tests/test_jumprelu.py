import torch

from irodori_tts.jumprelu import JumpGate, JumpReLUSAE


def test_rectangular_ste_threshold_receives_both_gradients():
    scores = torch.tensor([[0.97, 1.1], [1.0, 0.98], [1.02, 0.7]], requires_grad=True)
    log_theta = torch.zeros(2, requires_grad=True)
    values, gates = JumpGate.apply(scores, log_theta.exp(), 0.1)
    dv = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    loss = (values * dv).sum() + 0.25 * gates.sum()
    loss.backward()
    torch.testing.assert_close(values, torch.tensor([[0.0, 1.1], [0.0, 0.0], [1.02, 0.0]]))
    torch.testing.assert_close(scores.grad, torch.tensor([[0.0, 2.0], [0.0, 0.0], [5.0, 0.0]]))
    torch.testing.assert_close(log_theta.grad, torch.tensor([-97.5, -42.5]))


def test_code_sae_has_variable_support_and_uses_decoder_bias():
    model = JumpReLUSAE(2, 3, initial_threshold=0.5, bandwidth=0.1)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
        model.encoder.bias.zero_()
        model.bias.fill_(1.0)
    x = torch.tensor([[[1.0, 1.0]], [[2.0, 2.0]]])
    recon, z = model(x)
    assert z.count_nonzero(1).tolist() == [0, 3]
    torch.testing.assert_close(recon[0, 0], model.bias)
    torch.testing.assert_close(model.training_loss(x, 0.2), (recon - x).square().mean() + 0.3)
