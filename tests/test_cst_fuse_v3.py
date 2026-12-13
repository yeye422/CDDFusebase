import torch

from cst_fuse_v3.cst_lcr import LocalCrossModalRelation
from cst_fuse_v3.cst_spirl import FourStateGenerator, InteractionResponseLoss
from cst_fuse_v3.cst_wavelet import HaarDWT2D, HaarIDWT2D
from cst_fuse_v3.model import CSTFuseV3


def test_haar_round_trip_even_and_odd_sizes():
    dwt, idwt = HaarDWT2D(), HaarIDWT2D()
    for shape in ((2, 3, 16, 18), (1, 1, 15, 17)):
        source = torch.randn(shape)
        bands = dwt(source)
        reconstructed = idwt(bands.ll, bands.high, bands.output_size)
        torch.testing.assert_close(reconstructed, source, atol=1e-6, rtol=1e-6)


def test_lcr_null_probability_and_context_shape():
    module = LocalCrossModalRelation(channels=8)
    optical = torch.randn(2, 8, 7, 9)
    sar = torch.randn_like(optical)
    context, attention = module(optical, sar, return_attention=True)
    assert context.shape == optical.shape
    assert attention.shape == (2, 10, 7, 9)
    torch.testing.assert_close(attention.sum(1), torch.ones(2, 7, 9))


def test_model_starts_as_optical_identity_and_null_sar_is_exact():
    model = CSTFuseV3(channels=8, encoder_blocks=1).eval()
    statistics = {
        source: {
            "ll2": {"mean": [0.3], "std": [0.7], "q95": [0.4]},
            "h2": {"mean": [0.1, -0.1, 0.2], "std": [0.5, 0.6, 0.7], "q95": [0.2, 0.3, 0.4]},
            "h1": {"mean": [-0.2, 0.2, 0.1], "std": [0.7, 0.8, 0.9], "q95": [0.3, 0.4, 0.5]},
        }
        for source in ("optical", "sar")
    }
    model.reconstruction.set_band_statistics(statistics)
    optical = torch.rand(1, 1, 16, 16)
    sar = torch.rand_like(optical)
    with torch.inference_mode():
        output = model(optical, sar, clamp=False, return_details=True)
    torch.testing.assert_close(output.preclamp, optical, atol=2e-6, rtol=0)
    for module in model.modules():
        if module.__class__.__name__ == "WithBias_LayerNorm":
            module.bias.data.uniform_(-0.1, 0.1)
    for head in (
        model.reconstruction.ll2_head,
        model.reconstruction.h2_head,
        model.reconstruction.h1_head,
    ):
        torch.nn.init.normal_(head.body[-1].weight, std=0.05)
        torch.nn.init.normal_(head.body[-1].bias, std=0.05)
    with torch.inference_mode():
        null_error = model.verify_null_sar(optical)
    assert null_error < 2e-6
    assert output.residuals["ll2"].shape == (1, 1, 4, 4)
    assert output.residuals["h2"].shape == (1, 3, 4, 4)
    assert output.residuals["h1"].shape == (1, 3, 8, 8)


def test_four_states_reuse_identical_perturbation_field():
    generator = FourStateGenerator(representation="intensity", looks=3.0)
    sar = torch.full((1, 1, 16, 16), 0.4)
    mask = torch.zeros_like(sar)
    mask[..., 4:12, 5:11] = 1
    states = generator(sar, mask, 1.0)
    expected01 = (states.s00 * states.perturbation_field).clamp(0, 1)
    expected11 = (states.s10 * states.perturbation_field).clamp(0, 1)
    torch.testing.assert_close(states.s01, expected01)
    torch.testing.assert_close(states.s11, expected11)


def test_spirl_loss_is_finite_and_differentiable():
    loss = InteractionResponseLoss()
    f00 = torch.rand(1, 1, 16, 16, requires_grad=True)
    structure = torch.zeros_like(f00)
    structure[..., 4:12, 7:9] = 0.1
    noise = torch.randn_like(f00) * 0.01
    f10, f01, f11 = f00 + structure, f00 + noise, f00 + structure + noise
    mask = (structure != 0).float()
    values = loss(f00, f10, f01, f11, structure, mask)
    total = values["transfer"] + values["noise"] + values["interaction"]
    assert torch.isfinite(total)
    total.backward()
    assert f00.grad is not None
