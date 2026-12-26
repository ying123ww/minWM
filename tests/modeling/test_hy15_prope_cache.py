"""Check geometry reuse in the real HY autoregressive vision model on CPU."""

import copy

import torch

import minwm.modeling.hy15.causal as causal


def test_hy_geometry_cache_matches_per_layer_preparation(monkeypatch):
    torch.manual_seed(31)
    model = causal.ARHunyuanVideo_1_5_DiffusionTransformer(
        patch_size=[1, 2, 2],
        in_channels=4,
        concat_condition=False,
        hidden_size=32,
        heads_num=4,
        mm_double_blocks_depth=2,
        mm_single_blocks_depth=0,
        rope_dim_list=[2, 2, 4],
        text_projection="linear",
        text_states_dim=16,
        text_states_dim_2=16,
        attn_mode="torch",
        use_prope=True,
    ).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.final_layer.linear.weight, std=0.1)
        for block in model.double_blocks:
            torch.nn.init.normal_(block.img_mod.linear.weight, std=0.1)
            torch.nn.init.normal_(block.img_attn_prope_proj.weight, std=0.1)
    reference = copy.deepcopy(model)

    def use_per_layer_geometry(module, args, kwargs):
        if kwargs.get("ar_vision_inference"):
            kwargs["prope_geometry"] = None
        return args, kwargs

    for block in reference.double_blocks:
        block.register_forward_pre_hook(use_per_layer_geometry, with_kwargs=True)

    prepared = []
    prepare = causal.prepare_prope_geometry

    def record_prepare(**kwargs):
        geometry = prepare(**kwargs)
        prepared.append(geometry)
        return geometry

    monkeypatch.setattr(causal, "prepare_prope_geometry", record_prepare)
    with torch.no_grad():
        text_kwargs = dict(
            timestep_txt=torch.zeros(2),
            text_states=torch.randn(2, 5, 16),
            encoder_attention_mask=torch.ones(2, 5, dtype=torch.bool),
            cache_txt=True,
        )
        actual_cache = model.forward_txt(**text_kwargs)
        expected_cache = reference.forward_txt(**text_kwargs)
        hidden = torch.randn(2, 4, 2, 4, 4)
        previous_output = None
        for start in (0, 2):
            cameras = torch.eye(4).repeat(2, 2, 1, 1)
            cameras[:, 1, 0, 3] = 0.2 + start
            cameras[1, :, 1, 3] = 0.3
            intrinsics = torch.diag(torch.tensor([0.7, 0.8, 1.0])).repeat(2, 2, 1, 1)
            geometry_cache = {}
            for iteration in range(3):
                refresh = iteration == 2
                kwargs = dict(
                    hidden_states=hidden,
                    timestep=torch.full((4,), float(iteration)),
                    viewmats=cameras,
                    Ks=intrinsics,
                    rope_temporal_size=start + 2,
                    start_rope_start_idx=start,
                    cache_vision=refresh,
                )
                before = len(prepared)
                actual = model.forward_vision(
                    **kwargs, kv_cache=actual_cache, prope_geometry_cache=geometry_cache
                )
                assert len(prepared) - before == (1 if iteration == 0 else 0)
                expected = reference.forward_vision(**kwargs, kv_cache=expected_cache)
                if refresh:
                    for actual_kv, expected_kv in zip(actual, expected):
                        for key in ("k_vision", "v_vision"):
                            torch.testing.assert_close(
                                actual_kv[key], expected_kv[key], rtol=0, atol=0
                            )
                    actual_cache, expected_cache = actual, expected
                else:
                    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
                    assert torch.count_nonzero(actual[0]) > 0
                    if start == 2 and iteration == 0:
                        assert not torch.equal(actual[0], previous_output)
                    previous_output = actual[0]
            geometry_cache.clear()
