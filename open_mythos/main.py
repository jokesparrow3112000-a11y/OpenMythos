"""
Backward-compatibility shim.

The implementation of OpenMythos used to live in a single ~1000-line
``open_mythos.main`` module. It was split into focused submodules per the
§6.7 soft 800-line ceiling in ``CORE_GUARDRAILS.md``. This module now
re-exports every public symbol from its original location so that
``from open_mythos.main import X`` keeps working unchanged.
"""

from open_mythos.attention.gqa import GQAttention, _HAS_FLASH_ATTN
from open_mythos.attention.mla import MLAttention
from open_mythos.config import MythosConfig
from open_mythos.halting import ACTHalting
from open_mythos.injection import LTIInjection
from open_mythos.lora import LoRAAdapter
from open_mythos.model import OpenMythos
from open_mythos.moe import Expert, MoEFFN
from open_mythos.norm import RMSNorm
from open_mythos.recurrent import RecurrentBlock
from open_mythos.rope import apply_rope, loop_index_embedding, precompute_rope_freqs
from open_mythos.transformer_block import TransformerBlock

if _HAS_FLASH_ATTN:
    from flash_attn import flash_attn_func  # noqa: F401

__all__ = [
    "ACTHalting",
    "Expert",
    "GQAttention",
    "LTIInjection",
    "LoRAAdapter",
    "MLAttention",
    "MoEFFN",
    "MythosConfig",
    "OpenMythos",
    "RMSNorm",
    "RecurrentBlock",
    "TransformerBlock",
    "apply_rope",
    "loop_index_embedding",
    "precompute_rope_freqs",
]
