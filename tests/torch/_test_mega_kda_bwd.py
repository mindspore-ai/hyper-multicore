# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Compare the fused backward with an independent causal token recurrence."""


def test_gate_gradient_boundaries():
    import torch
    import torch.nn.functional as F
    import torch_npu

    from hyper_multicore import shmem
    from hyper_multicore.modules.mega_kda import MegaKda

    torch.npu.set_device(0)
    torch.set_num_threads(4)
    device = torch.device("npu", 0)
    generator = torch.Generator().manual_seed(1234)
    module = MegaKda(hidden_size=2048, num_heads=16, head_dim=128,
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
    x = (torch.randn((1, 128, 2048), generator=generator) * .5).to(device=device, dtype=torch.bfloat16)
    dy = (torch.randn((1, 128, 2048), generator=generator) * .5).to(device=device, dtype=torch.bfloat16)

    def reference(value):
        def convolve(z, weight):
            z = F.conv1d(z.transpose(1, 2), weight, padding=3, groups=2048)[..., :128]
            return F.silu(z.float()).to(value.dtype).transpose(1, 2).contiguous().view(1, 128, 16, 128)

        def normalize(z):
            z = z.float()
            return (z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6)).to(value.dtype)

        q = normalize(convolve(module.q_proj(value), module.q_conv1d_weight))
        k = normalize(convolve(module.k_proj(value), module.k_conv1d_weight))
        v = convolve(module.v_proj(value), module.v_conv1d_weight)
        raw_g = module.f_b_proj(module.f_a_proj(value)).view(1, 128, 16, 128).float()
        gate = -5. * torch.sigmoid(module.A_log.exp().view(1, 1, 16, 1) * (raw_g + module.dt_bias.view(1, 1, 16, 128)))
        beta = module.b_proj(value).float().sigmoid()
        state = torch.zeros((1, 16, 128, 128), device=device, dtype=torch.float32)
        outputs = []
        for index in range(128):
            key = k[:, index].float()
            state = state * gate[:, index].exp().unsqueeze(-1)
            residual = v[:, index].float() - (key.unsqueeze(-1) * state).sum(dim=-2)
            state = state + key.unsqueeze(-1) * (beta[:, index].unsqueeze(-1) * residual).unsqueeze(-2)
            outputs.append(((q[:, index].float().unsqueeze(-1) * state).sum(dim=-2) * module.scale).to(value.dtype))
        out = torch.stack(outputs, dim=1)
        out = torch_npu.npu_rms_norm(out, module.o_norm_weight, module.rms_norm_eps)[0]
        output_gate = module.g_b_proj(module.g_a_proj(value)).view(1, 128, 16, 128).sigmoid()
        return module.o_proj((out * output_gate).reshape(1, 128, 2048))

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
        for name in expected:
            a, b = actual[name].double(), expected[name].double()
            assert a.isfinite().all() and b.isfinite().all(), name
            norm = b.norm().item()
            error = (a - b).norm().item()
            relative = error / norm if norm else (0. if error == 0 else float("inf"))
            print(f"{name}: relative_l2={relative:.9g} max_abs={(a-b).abs().max().item():.9g}", flush=True)
            assert relative <= (.01 if name == "out" else .02), (name, relative)
    finally:
        module.release_resources()
    state = shmem.debug_state()
    assert state["state"] == "Uninitialized" and state["reference_count"] == 0, state
