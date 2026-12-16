from __future__ import annotations

import torch


class VLAObserver:
    """Captures intermediate PyTorch vision, fusion, policy, phase, and motor activations via forward hooks."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.activations: dict[str, torch.Tensor] = {}
        self.inputs_cache: dict[str, torch.Tensor] = {}
        self.handles: list[torch.utils.hooks.RemovableHandle] = []

        self.attach_output("vision_1", model.vision_pool1)
        self.attach_linear("hidden_1", model.policy_hidden_1, model.h1_gate)
        self.attach_linear("hidden_2", model.policy_hidden_2, model.h2_gate)
        self.attach_linear("phase_head", model.phase_head, None)
        self.attach_linear("motor_head", model.motor_head, None)
        self.attach_linear("action_head", model.action_type_head, None)

    def attach_output(self, name: str, module: torch.nn.Module) -> None:
        def hook(_module, _inputs, output):
            self.activations[name] = output.detach().float().cpu().squeeze(0).clone()

        self.handles.append(module.register_forward_hook(hook))

    def attach_linear(
        self,
        name: str,
        linear_mod: torch.nn.Module,
        post_mod: torch.nn.Module | None,
    ) -> None:
        def pre_hook(_module, inputs, _output):
            if inputs:
                self.inputs_cache[name] = inputs[0].detach().float().cpu().squeeze(0).clone()

        self.handles.append(linear_mod.register_forward_hook(pre_hook))
        if post_mod is not None:
            def post_hook(_module, _inputs, output):
                self.activations[name] = output.detach().float().cpu().squeeze(0).clone()

            self.handles.append(post_mod.register_forward_hook(post_hook))

    def clear(self) -> None:
        self.activations.clear()
        self.inputs_cache.clear()

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
