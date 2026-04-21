"""Per-layer attention dispatch for Gemma-4 / Teutonic-III.

Teutonic-III has 18 layers, 15 sliding (head_dim=256) and 3 full
(head_dim=512, sliding_window=None). FA2 can't handle the full layers
because head_dim>256, but can handle the sliding layers. This module
patches a loaded model so sliding layers dispatch FA2 while full layers
stay on SDPA. Gemma4TextAttention.forward reads
`self.config._attn_implementation` every call, so giving each layer its
own copied config with the right value is sufficient — no forward
modification required.

Apply the patch AFTER `AutoModelForCausalLM.from_pretrained(...)` and
BEFORE DDP or torch.compile wrapping. The patched attribute
(`layer.self_attn.config`) is not part of state_dict, so on resume the
patch must be reapplied after loading weights."""

from __future__ import annotations

import copy
import logging
from typing import Callable

log = logging.getLogger(__name__)


def apply_mixed_fa2_sdpa_patch(
    model,
    sliding_impl: str = "flash_attention_2",
    full_impl: str = "sdpa",
    logger: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Mutate `model` so sliding layers dispatch `sliding_impl` and full
    layers dispatch `full_impl`. Returns a dict with counts of each impl."""
    emit = logger or log.info
    layer_types = list(getattr(model.config, "layer_types", []))
    if not layer_types:
        raise RuntimeError(
            "model.config.layer_types is missing or empty — is this a Gemma-4 model?"
        )
    if len(layer_types) != len(model.model.layers):
        raise RuntimeError(
            f"layer_types length ({len(layer_types)}) != model.model.layers count "
            f"({len(model.model.layers)})"
        )

    counts: dict[str, int] = {}
    for i, layer in enumerate(model.model.layers):
        lt = layer_types[i]
        impl = sliding_impl if lt == "sliding_attention" else full_impl
        per_cfg = copy.copy(model.config)
        per_cfg._attn_implementation = impl
        layer.self_attn.config = per_cfg
        counts[impl] = counts.get(impl, 0) + 1
    emit(f"applied mixed attn patch: {counts}")
    return counts
