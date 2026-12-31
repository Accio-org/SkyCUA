"""Research extension only. Not enabled in the reference step-150 recipe."""
import torch
import torch.nn.functional as F


def paired_loss(with_plan, without_plan, *, planned_prompt, bare_prompt, planned_target, bare_target):
    """Align the prediction positions. Both inputs must come from the same underlying state."""
    if not planned_prompt.plan_visible or bare_prompt.plan_visible:
        raise ValueError("Plan visibility mismatch")
    if planned_target != bare_target:
        raise ValueError("Action labels disagree")
    for field in ("image_grid_thw", "pixel_values"):
        if not torch.equal(getattr(planned_prompt, field), getattr(bare_prompt, field)):
            raise ValueError(f"Different {field} after prompt compilation")
    if with_plan.shape != without_plan.shape or with_plan.ndim != 1:
        raise ValueError("Expected matching action-position state vectors")
    return 1 - F.cosine_similarity(without_plan.float(), with_plan.detach().float(), dim=0)
