# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Compare the fused backward with an independent causal token recurrence."""


def test_head_counts():
    import os
    import json
    from pathlib import Path
    heads = int(os.environ["MEGAKDA_TEST_HEADS"])
    hidden = 512
    projection = heads * 128
    import torch
    import torch.nn.functional as F
    import torch_npu

    from hyper_multicore import shmem
    from hyper_multicore.modules.mega_kda import MegaKda

    torch.npu.set_device(0)
    torch.set_num_threads(4)
    device = torch.device("npu", 0)
    generator = torch.Generator().manual_seed(1234)
    module = MegaKda(hidden_size=hidden, num_heads=heads, head_dim=128,
                     dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if name == "A_log":
                value = (torch.rand(parameter.shape, generator=generator) * 3 + 1).log()
            elif name == "o_norm_weight":
                value = torch.ones(parameter.shape)
            else:
                value = torch.randn(parameter.shape, generator=generator) * (.1 if name == "dt_bias" else .02)
            parameter.copy_(value.to(device=device, dtype=parameter.dtype))
    # Two chunks exercise all 15/16, 31/32 and 47/48 boundaries in each chunk.
    x = (torch.randn((1, 128, hidden), generator=generator) * .5).to(device=device, dtype=torch.bfloat16)
    dy = (torch.randn((1, 128, hidden), generator=generator) * .5).to(device=device, dtype=torch.bfloat16)

    def reference(value):
        def convolve(z, weight):
            # Match the fused kernel: FP32 convolution/SiLU, with Q/K stored
            # only after FP32 L2 normalization; V has its own BF16 store.
            z = F.conv1d(z.float().transpose(1, 2), weight.float(), padding=3, groups=projection)[..., :128]
            return F.silu(z).transpose(1, 2).contiguous().view(1, 128, heads, 128)

        def normalize(z):
            z = z.float()
            return (z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6)).to(value.dtype)

        q = normalize(convolve(module.q_proj(value), module.q_conv1d_weight))
        k = normalize(convolve(module.k_proj(value), module.k_conv1d_weight))
        v = convolve(module.v_proj(value), module.v_conv1d_weight).to(value.dtype)
        raw_g = module.f_b_proj(module.f_a_proj(value)).view(1, 128, heads, 128).float()
        gate = -5. * torch.sigmoid(module.A_log.exp().view(1, 1, heads, 1) * (raw_g + module.dt_bias.view(1, 1, heads, 128)))
        beta = module.b_proj(value).float().sigmoid()
        state = torch.zeros((1, heads, 128, 128), device=device, dtype=torch.float32)
        outputs = []
        for index in range(128):
            key = k[:, index].float()
            state = state * gate[:, index].exp().unsqueeze(-1)
            residual = v[:, index].float() - (key.unsqueeze(-1) * state).sum(dim=-2)
            state = state + key.unsqueeze(-1) * (beta[:, index].unsqueeze(-1) * residual).unsqueeze(-2)
            outputs.append(((q[:, index].float().unsqueeze(-1) * state).sum(dim=-2) * module.scale).to(value.dtype))
        out = torch.stack(outputs, dim=1)
        out = out.float()
        out = out * torch.rsqrt(out.square().mean(dim=-1, keepdim=True) + module.rms_norm_eps)
        out = out * module.o_norm_weight.float()
        output_gate = module.g_b_proj(module.g_a_proj(value)).view(1, 128, heads, 128).float().sigmoid()
        return module.o_proj((out * output_gate).to(value.dtype).reshape(1, 128, projection))

    def gradients(forward):
        module.zero_grad(set_to_none=True)
        value = x.detach().requires_grad_(True)
        out = forward(value)
        out.backward(dy)
        result = {"out": out.detach().cpu(), "dx": value.grad.detach().cpu()}
        for name, parameter in module.named_parameters():
            assert parameter.grad is not None, name
            result[name] = parameter.grad.detach().cpu()
        return result

    try:
        expected = gradients(reference)
        actual = gradients(module)
        metrics = {}
        for name in expected:
            a, b = actual[name].double(), expected[name].double()
            assert a.isfinite().all() and b.isfinite().all(), name
            norm = b.norm().item()
            error = (a - b).norm().item()
            relative = error / norm if norm else (0. if error == 0 else float("inf"))
            metrics[name] = {"relative_l2": relative, "max_abs": float((a-b).abs().max())}
            print(f"{name}: relative_l2={relative:.9g} max_abs={(a-b).abs().max().item():.9g}", flush=True)
            metrics[name]["limit"] = .01 if name == "out" else .02
            metrics[name]["passed"] = relative <= metrics[name]["limit"]
    finally:
        module.release_resources()
    destination = Path(os.environ["MEGAKDA_HEAD_REPORT_DIR"])
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"heads-{heads}.json").write_text(json.dumps(
        {"status": "PASS" if all(m["passed"] for m in metrics.values()) else "FAIL",
         "heads": heads, "hidden_size": hidden, "metrics": metrics}, indent=2))
    state = shmem.debug_state()
    assert state["state"] == "Uninitialized" and state["reference_count"] == 0, state

    failures = {name: data for name, data in metrics.items() if not data["passed"]}
    assert not failures, failures
