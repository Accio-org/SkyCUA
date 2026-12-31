"""Frozen native teacher readout shared by the training and WebArena pipelines."""
from dataclasses import dataclass, replace

import torch
from torch import Tensor


@dataclass(frozen=True)
class TeacherCoTPrompt:
    input_ids: Tensor
    attention_mask: Tensor
    mm_token_type_ids: Tensor
    pixel_values: Tensor
    image_grid_thw: Tensor
    boundary_pos: int
    mode: str = "native_think"

    def to(self, device: torch.device | str) -> "TeacherCoTPrompt":
        return replace(
            self,
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            mm_token_type_ids=self.mm_token_type_ids.to(device),
            pixel_values=self.pixel_values.to(device),
            image_grid_thw=self.image_grid_thw.to(device),
        )


def extract_teacher_boundary_state(
    model: torch.nn.Module,
    teacher_prompt: TeacherCoTPrompt,
) -> Tensor:
    """Return the detached FP32 native-route hidden state at ``boundary_pos``."""
    if not hasattr(teacher_prompt, "boundary_pos"):
        raise ValueError("teacher_prompt must expose boundary_pos")
    boundary_pos = int(teacher_prompt.boundary_pos)
    length = int(teacher_prompt.input_ids.shape[1])
    if not 0 <= boundary_pos < length:
        raise ValueError(f"boundary_pos {boundary_pos} outside prompt length {length}")

    was_training = model.training
    if was_training:
        model.eval()
    try:
        with torch.no_grad(), model.native_route():
            model.base.model.rope_deltas = None
            result = model.base.model(
                input_ids=teacher_prompt.input_ids,
                attention_mask=teacher_prompt.attention_mask,
                pixel_values=teacher_prompt.pixel_values,
                image_grid_thw=teacher_prompt.image_grid_thw,
                mm_token_type_ids=teacher_prompt.mm_token_type_ids,
                use_cache=False,
                return_dict=True,
            )
            hidden = result.last_hidden_state[0, boundary_pos]
            model.base.model.rope_deltas = None
    finally:
        if was_training:
            model.train()
    return hidden.detach().float().clone()
