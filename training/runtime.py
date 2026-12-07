"""Memory reductions that preserve the response-only learning objective."""

from __future__ import annotations

from contextlib import contextmanager
from types import MethodType


def expanded_kv_attention(module, query, key, value, attention_mask, **kwargs):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    groups = query.shape[1] // key.shape[1]
    key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    proxy = SimpleNamespace(
        num_key_value_groups=1,
        is_causal=module.is_causal,
        layer_idx=getattr(module, "layer_idx", 0),
    )
    # Native GQA forces the quadratic math path when this Windows wheel has no Flash kernel.
    # Expanded KV permits the fused efficient kernel while retaining the original cache/mask.
    context = (
        sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION])
        if query.is_cuda
        else nullcontext()
    )
    with context:
        return sdpa_attention_forward(proxy, query, key, value, attention_mask, **kwargs)


def configure_attention(model, torch):
    if torch.cuda.is_available() and not torch.backends.cuda.is_flash_attention_available():
        from transformers import AttentionInterface, AttentionMaskInterface
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        name = "trader_sdpa_expanded_kv"
        AttentionInterface.register(name, expanded_kv_attention)
        AttentionMaskInterface.register(name, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
        model.set_attn_implementation(name)
        return name
    return model.config._attn_implementation


def completion_loss(model, batch, torch):
    labels = batch["labels"]
    count = int((labels[0] != -100).sum())
    if count < 1 or not bool((labels[:, -count:] != -100).all()):
        raise ValueError("A complete, contiguous answer suffix is required.")
    output = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        logits_to_keep=count + 1,
        use_cache=False,
    )
    # The token preceding the answer predicts its first token; the last logit predicts past EOS.
    logits = output.logits[:, :-1, :].float()
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels[:, -count:].reshape(-1)
    )


def restore_frozen_precision(model, dtype, torch):
    saved = 0
    for module in [model.get_input_embeddings(), model.get_output_embeddings()]:
        weight = module.weight
        if not weight.requires_grad and weight.dtype == torch.float32:
            saved += weight.numel() * (
                weight.element_size() - torch.empty((), dtype=dtype).element_size()
            )
            module.to(dtype=dtype)
    return saved


@contextmanager
def dora_inference(model, torch, *, training=False):
    """Reuse only the row scale vector, not a dense LoRA weight for every decoding token."""
    replaced = []
    info = {"cached_elements": 0}
    try:
        for outer in model.modules():
            if not hasattr(outer, "lora_magnitude_vector"):
                continue
            for name, magnitude in outer.lora_magnitude_vector.items():
                from peft.tuners.lora.dora import DoraLinearLayer
                from peft.utils.integrations import dequantize_module_weight

                if type(magnitude) is not DoraLinearLayer:
                    continue
                a, b = outer.lora_A[name], outer.lora_B[name]
                with torch.no_grad():
                    delta = magnitude.get_lora_weight(a, b).to(a.weight.dtype)
                    weight = dequantize_module_weight(outer.get_base_layer()).to(a.weight.dtype)
                    norm = magnitude.get_weight_norm(weight, delta, outer.scaling[name])
                    norm = norm.detach().view(1, -1)
                    del delta, weight
                original = magnitude.forward

                def fast(
                    self,
                    x,
                    *,
                    lora_A,
                    lora_B,
                    scaling,
                    base_layer,
                    base_result=None,
                    adapter_name="default",
                    _norm=norm,
                    _original=original,
                    _name=name,
                ):
                    if base_result is None or adapter_name != _name:
                        return _original(
                            x,
                            lora_A=lora_A,
                            lora_B=lora_B,
                            scaling=scaling,
                            base_layer=base_layer,
                            base_result=base_result,
                            adapter_name=adapter_name,
                        )
                    base = base_result
                    if base_layer.bias is not None:
                        base = base - base_layer.bias
                    # Keep the magnitude parameter differentiable; only its denominator is detached
                    # in the original DoRA objective. AMP outputs stay in the base result dtype.
                    scale = self.weight.view(1, -1) / _norm
                    value = (scale - 1) * base + scale * lora_B(lora_A(x)) * scaling
                    return value.to(base_result.dtype) if torch.is_autocast_enabled() else value

                replaced.append((magnitude, original))
                magnitude.forward = MethodType(fast, magnitude)
                info["cached_elements"] += norm.numel()
        yield info
    finally:
        for module, original in replaced:
            module.forward = original
