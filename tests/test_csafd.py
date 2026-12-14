"""Focused unit checks for CSAFD V1 and B0 partial loading."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from csafd import CSAFD, CSAFDCDDFuse, LocalRelation


def test_zero_initialised_csafd_is_exact_partition_for_even_and_odd_shapes():
    torch.manual_seed(201)
    module = CSAFD(channels=8, descriptor_channels=4).eval()
    for shape in ((2, 8, 16, 20), (1, 8, 15, 17)):
        optical = torch.randn(*shape)
        sar = torch.randn_like(optical)
        outputs = module(optical, sar)
        optical_base, optical_detail, sar_base, sar_detail = outputs
        assert all(output.shape == optical.shape for output in outputs)
        torch.testing.assert_close(optical_base + optical_detail, optical, atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(sar_base + sar_detail, sar, atol=2e-6, rtol=1e-6)


def test_local_relation_honours_empty_sar_mask_without_nan():
    torch.manual_seed(202)
    module = LocalRelation(input_channels=6, descriptor_channels=4)
    optical = torch.randn(1, 6, 5, 7)
    sar = torch.randn_like(optical)
    optical_relation, sar_relation = module(optical, sar, torch.zeros(1, 1, 5, 7))
    for relation in (optical_relation, sar_relation):
        assert all(torch.isfinite(value).all() for value in relation.values())
        assert relation["weights"].abs().sum() == 0
        assert torch.all(relation["uncertainty"] == 1)


def test_offset_scores_match_unfold_forward_and_backward():
    torch.manual_seed(206)
    relation = LocalRelation(input_channels=6, descriptor_channels=4)
    query = torch.randn(2, 4, 5, 7, requires_grad=True)
    target = torch.randn_like(query, requires_grad=True)
    windows = torch.nn.functional.unfold(target, kernel_size=3, padding=1)
    reference = (query.unsqueeze(2) * windows.reshape(2, 4, 9, 5, 7)).sum(dim=1)
    actual = relation._offset_scores(query, target)
    torch.testing.assert_close(actual, reference)
    upstream = torch.randn_like(reference)
    reference_grads = torch.autograd.grad(reference, (query, target), upstream)
    actual_grads = torch.autograd.grad(actual, (query, target), upstream)
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual_grad, reference_grad, atol=2e-6, rtol=2e-6)


def test_relation_module_has_finite_nonzero_gradients():
    torch.manual_seed(203)
    module = CSAFD(channels=8, descriptor_channels=4)
    optical = torch.randn(1, 8, 12, 12)
    sar = torch.randn_like(optical)
    _, diagnostics = module(optical, sar, return_diagnostics=True)
    relation_loss = sum(value.square().mean() for value in diagnostics["relations"].values())
    relation_loss.backward()
    gradients = [parameter.grad for parameter in module.relations.parameters()]
    assert gradients and all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(gradient.abs().sum() > 0 for gradient in gradients)


def test_zero_initialisation_gradient_contract():
    torch.manual_seed(204)
    module = CSAFD(channels=8, descriptor_channels=4)
    optical = torch.randn(1, 8, 12, 12)
    sar = torch.randn_like(optical)
    loss = sum(value.square().mean() for value in module(optical, sar))
    loss.backward()
    output_parameters = [
        module.optical_base.output.weight,
        module.sar_base.output.weight,
        module.optical_detail.output1.weight,
        module.optical_detail.output2.weight,
        module.sar_detail.output1.weight,
        module.sar_detail.output2.weight,
    ]
    assert all(parameter.grad is not None for parameter in output_parameters)
    assert any(parameter.grad.abs().sum() > 0 for parameter in output_parameters)
    # Exact identity requires zero final projections, so the first image-loss
    # backward cannot yet reach upstream relation parameters.
    assert all(parameter.grad is None or parameter.grad.abs().sum() == 0 for parameter in module.relations.parameters())


def test_full_model_shapes_and_feature_interface():
    torch.manual_seed(205)
    model = CSAFDCDDFuse(channels=64, descriptor_channels=8).eval()
    optical = torch.rand(1, 1, 16, 16)
    sar = torch.rand_like(optical)
    fused, features = model(optical, sar, return_features=True)
    assert fused.shape == optical.shape
    assert set(features) == {
        "optical_base", "optical_detail", "sar_base", "sar_detail",
        "fused_base", "fused_detail", "csafd",
    }
    assert all(features[name].shape == (1, 64, 16, 16) for name in (
        "optical_base", "optical_detail", "sar_base", "sar_detail", "fused_base", "fused_detail"
    ))


def test_activation_checkpointing_preserves_output_and_parameter_gradients():
    torch.manual_seed(207)
    reference = CSAFDCDDFuse(descriptor_channels=4)
    recompute = CSAFDCDDFuse(descriptor_channels=4, activation_checkpointing=True)
    recompute.load_state_dict(reference.state_dict(), strict=True)
    optical = torch.rand(1, 1, 8, 8)
    sar = torch.rand_like(optical)
    expected = reference(optical, sar)
    actual = recompute(optical, sar)
    torch.testing.assert_close(actual, expected)
    expected.mean().backward()
    actual.mean().backward()
    for (name, baseline), candidate in zip(reference.named_parameters(), recompute.parameters()):
        torch.testing.assert_close(candidate.grad, baseline.grad, msg=name)


def test_real_b0_partial_loading_when_checkpoint_is_available():
    checkpoint_path = Path(__file__).resolve().parents[1] / "models" / "qxslab_saropt_from_ivf" / "CDDFuse_OS_20260924_012025" / "best.pth"
    if not checkpoint_path.exists():
        return
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = CSAFDCDDFuse(descriptor_channels=4, activation_checkpointing=True)
    csafd_before = model.csafd.optical_base.output.weight.detach().clone()
    report = model.load_b0_checkpoint(checkpoint)
    assert report["loaded"] == ("CDDF_Encoder", "CDDF_Decoder", "BaseFuseLayer", "DetailFuseLayer")
    assert report["csafd_loaded"] is False
    assert report["encoder"]["ignored_legacy_heads"]
    assert torch.equal(model.shared_encoder.patch_embed.proj.weight, checkpoint["CDDF_Encoder"]["patch_embed.proj.weight"])
    assert torch.equal(model.base_fusion.attn.scale, checkpoint["BaseFuseLayer"]["attn.scale"])
    assert torch.equal(model.csafd.optical_base.output.weight, csafd_before)


if __name__ == "__main__":
    test_zero_initialised_csafd_is_exact_partition_for_even_and_odd_shapes()
    test_local_relation_honours_empty_sar_mask_without_nan()
    test_offset_scores_match_unfold_forward_and_backward()
    test_relation_module_has_finite_nonzero_gradients()
    test_zero_initialisation_gradient_contract()
    test_full_model_shapes_and_feature_interface()
    test_activation_checkpointing_preserves_output_and_parameter_gradients()
    test_real_b0_partial_loading_when_checkpoint_is_available()
    print("CSAFD unit checks passed.")
