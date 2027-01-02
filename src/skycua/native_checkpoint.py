"""Rebuild signatures from local assets and the unsigned checkpoint payload."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

from . import native_protocol as protocol
from .bundle import policy_weights
from ._venus_prompts import FULL, compact
from .benchmarks import DEFAULT_VENUS2_USER_PROMPT
from .native_protocol import (DOMAINS, FORMAT_VERSION, FormatSignature, GROUNDING_VISUAL_PROFILE,
                              checkpoint_profile, require_format_signature)
from .unified_actions import OP_NAMES_V3, OP_NAMES_V4


def browser_signature(signature, *, feedback=False, variable_scroll=False):
    """A signed checkpoint may already include the runtime receipt policy."""
    if signature.domain == "browser" and feedback:
        history = signature.history_policy
        while history.endswith("/fast-state-receipt"):
            history = history.removesuffix("/fast-state-receipt")
        signature = replace(signature, history_policy=history)
    return protocol.browser_signature(signature, feedback=feedback, variable_scroll=variable_scroll)


def deployment_signature(signature, args):
    if (signature.domain == "browser" and getattr(args, "policy", "unified") != "native"
            and getattr(args, "fast_state_feedback", False)):
        signature = replace(signature, history_policy=signature.history_policy.removesuffix("/fast-state-receipt"))
    return protocol.deployment_signature(signature, args)


def digest(*paths, prefix=b""):
    h = hashlib.sha256(prefix)
    for path in paths:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def xml_signature(root, domain, version, checkpoint, *, slow_plan_handoff=False, **kwargs):
    """Shared evaluation/checkpoint identity. Include renderer, actual schema and extensions."""
    from .agent_venus_protocol import ASSETS
    root = Path(root)
    moe = version == protocol.AGENT_VENUS
    if version not in protocol.XML_FORMATS or moe != (root/"encoding_qwen4.py").is_file():
        raise ValueError("Wrong XML protocol for backbone")
    template = (digest(root/"processing_qwen4.py", root/"encoding_qwen4.py", root/"tokenization_qwen4.py")
                if moe else digest(root/"chat_template.jinja"))
    tokenizer = digest(root/("tiktoken.model" if moe else "tokenizer.json"), root/"tokenizer_config.json")
    tools = json.dumps(protocol.xml_tools(domain), ensure_ascii=False).encode()
    fast = protocol.xml_system(domain, "{user_task}", "fast", version).encode()
    slow = protocol.xml_system(domain, "{user_task}", "native", version, slow_plan_handoff=slow_plan_handoff).encode()
    return FormatSignature(
        domain, digest(root/"config.json", root/"preprocessor_config.json"), checkpoint, template, tokenizer,
        digest(ASSETS/"system.txt", prefix=fast), digest(ASSETS/"system.txt", ASSETS/"tools.json", prefix=slow+tools),
        format_version=version, official_commit="agent-venus-tools-v1", action_version=4, action_table=OP_NAMES_V4,
        coordinate_policy="screen-0-999", history_policy="structured-tools-v1",
        assistant_boundary="qwen4/think-close" if moe else FormatSignature.assistant_boundary,
        writer=(*protocol.XML_PREFIXES.values(), protocol.XML_STOP, 32, 96, protocol.MOBILE_EXTENSION), **kwargs)


def signatures(base, directory, metadata):
    root = Path(base)
    config = metadata["model"]
    unsigned = {k: v for k, v in metadata.items() if k != "format_signature"}
    checkpoint = digest(policy_weights(directory),
                        prefix=json.dumps(unsigned, sort_keys=True).encode())
    identity = digest(root/"config.json", root/"preprocessor_config.json")
    if "backbone_type" not in config:
        # Legacy v3 signatures included the original cache directory.
        original = unsigned.get("base_model", str(root.resolve()))
        if metadata.get("format_signature"):
            original = metadata["format_signature"]["desktop"]["base_model"].rsplit("/", 1)[0]
        identity = original + "/" + identity
    moe = config.get("backbone_type") == "qwen4_moe"
    template = (digest(root/"processing_qwen4.py", root/"encoding_qwen4.py", root/"tokenization_qwen4.py")
                if moe else digest(root/"chat_template.jinja"))
    tokenizer = digest(root/("tiktoken.model" if moe else "tokenizer.json"), root/"tokenizer_config.json")
    variant = config["fast_system_prompt_variant"]
    slow = config["native_system_prompt_variant"]
    if any(v not in ("full", "compact") for v in (variant, slow)):
        raise ValueError("Unknown prompt variant")
    version = config["action_version"]

    def policy(signature):
        if config.get("fast_keep_last_think", False):
            marker = f"/fast-last-think-{config.get('fast_think_max_tokens', 384)}"
            signature = replace(signature, history_policy=signature.history_policy + marker)
        return browser_signature(signature, feedback=config.get("fast_state_feedback", False),
                                 variable_scroll=config.get("variable_browser_scroll", False))

    planning = config.get("slow_plan_handoff", False)
    result = {}
    for domain in DOMAINS:
        grounding = domain == "grounding"
        fmt = config.get("format_version")
        if fmt in protocol.XML_FORMATS:
            if version != 4 or (variant, slow) != ("compact", "full") or moe != (fmt == protocol.AGENT_VENUS):
                raise ValueError("Incompatible XML configuration")
            signature = xml_signature(
                root, domain, fmt, checkpoint, slow_plan_handoff=planning,
                visual_profile=GROUNDING_VISUAL_PROFILE if grounding else checkpoint_profile(config),
                num_latent_slots=config["num_latent_slots"], prefix_bidir=config.get("prefix_bidir", False),
                entropy_definition="masked-op-nats/max-endpoint-patch-over-log-grid-v1")
            result[domain] = policy(signature)
            continue
        def prompt_digest(v, plan=False):
            system = DEFAULT_VENUS2_USER_PROMPT if grounding else (FULL[domain] if v == "full" else compact(domain))
            if plan and not grounding:
                system += protocol.PLAN_HANDOFF
            return hashlib.sha256(system.encode()).hexdigest()
        signature = FormatSignature(
            domain, identity, checkpoint, template, tokenizer, prompt_digest(variant), prompt_digest(slow, planning),
            fast_system_prompt_variant=variant, native_system_prompt_variant=slow, action_version=version,
            assistant_boundary="qwen4/think-close" if moe else FormatSignature.assistant_boundary,
            action_table=OP_NAMES_V4 if version == 4 else OP_NAMES_V3,
            visual_profile=GROUNDING_VISUAL_PROFILE if grounding else checkpoint_profile(config),
            num_latent_slots=config["num_latent_slots"], prefix_bidir=config.get("prefix_bidir", False),
            entropy_definition="masked-op-nats/max-endpoint-patch-over-log-grid-v1")
        result[domain] = policy(signature)
    return result


def _check_quantized_backbone_layout(base: Path, model_cfg: dict) -> bool:
    """Return True if base is an explicitly opted-in quantized derivative matching architecture."""
    if os.getenv("SKYCUA_ALLOW_QUANTIZED_BACKBONE", "0") != "1":
        return False
    cfg_path = base / "config.json"
    if not cfg_path.is_file():
        return False
    base_cfg = json.loads(cfg_path.read_text())
    if "quantization_config" not in base_cfg:
        return False
    text = base_cfg.get("text_config", {})
    if (
        base_cfg.get("model_type") != model_cfg.get("backbone_type")
        or text.get("hidden_size") != model_cfg.get("hidden_size")
        or tuple(text.get("layer_types", ())) != tuple(model_cfg.get("layer_types", ()))
    ):
        raise ValueError("Quantized backbone architecture does not match checkpoint layout")
    return True


def verify_checkpoint(base, directory, *, format_version, system_prompt_variant="compact", native_system_prompt_variant="full", action_version=None):
    metadata = json.loads((Path(directory)/"config.json").read_text())
    config = metadata["model"]
    if config.get("format_version", "legacy") != format_version:
        raise ValueError("Checkpoint format mismatch")
    actual = metadata.get("format_signature")
    if format_version == "legacy" and actual is None:
        return {}
    if (format_version not in protocol.NATIVE_FORMATS or config.get("fast_system_prompt_variant") != system_prompt_variant
            or config.get("native_system_prompt_variant") != native_system_prompt_variant
            or action_version is not None and config.get("action_version") != action_version
            or not isinstance(actual, dict) or set(actual) != set(DOMAINS)):
        raise ValueError("Missing or incompatible checkpoint format signature")
    quantized_ok = _check_quantized_backbone_layout(Path(base), config)
    expected = signatures(base, directory, metadata)
    for domain, signature in expected.items():
        if quantized_ok:
            # config.json carries quantization_config; still verify policy weights, tokenizer, template, and prompts.
            signature = replace(signature, base_model=actual[domain]["base_model"])
        require_format_signature(signature, actual[domain])
    return expected
