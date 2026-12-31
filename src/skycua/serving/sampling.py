"""Generation settings shared by the three vLLM routes."""


def default_budget(mode):
    return 8192 if mode in ("native_think", "skycua_dual") else 2048


def generation_options(request, format_version):
    """Per-request native decoding. Writer decoding has a separate greedy policy."""
    thinking = request.mode in ("native_think", "skycua_dual")
    options = (dict(temperature=1.0, top_p=.95, top_k=20, seed=42)
               if thinking and format_version != "agent_venus_v1" else dict(temperature=0.0))
    overrides = request.context.get("sampling", {})
    options.update({k: overrides[k] for k in ("temperature", "top_p", "top_k", "seed") if k in overrides})
    if options.get("top_k") == 0:
        options["top_k"] = -1
    return options


def sampling_options(request, prompt, processor, max_model_len, *, writer=False, limit=None, format_version=None):
    """Return None when even one generated token would exceed the context."""
    options = {"temperature": 0.0} if writer else generation_options(request, format_version)
    budget = limit or request.max_new_tokens or default_budget(request.mode)
    length = len(prompt["prompt_token_ids"])
    # The template has one placeholder per image. vLLM expands each to a
    # merged patch grid, which can add thousands of tokens for ten frames.
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None:
        for image in prompt.get("multi_modal_data", {}).get("image", ()):
            patches = image_processor.get_number_of_image_patches(
                image.height, image.width, prompt.get("mm_processor_kwargs")
            )
            length += patches // image_processor.merge_size**2 - 1
    remaining = max_model_len - length
    if remaining <= 0:
        return None
    if budget > remaining:
        budget = min(remaining, max(64, remaining - 16))
    return dict(**options, max_tokens=budget, skip_special_tokens=False)
