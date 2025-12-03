#!/usr/bin/env python3
"""
Train SmolLM2-135M with MLHA + Mixture of Experts (MoE) from Scratch

Features:
- Multi-Latent Head Attention (MLHA) - reduced parameter count
- Mixture of Experts (MoE) - sparse expert routing for efficient scaling
- Train from scratch (random initialization)
- TF32 precision for Ampere GPUs
- BF16 mixed precision training (CUDA) or FP16 (MPS)
- Flash Attention (scaled_dot_product_attention)
- AdamW optimizer with cosine schedule
- Checkpoint saving every 1000 steps
- Text generation every 500 steps
- Training from input.txt
- Train for 10000 steps total
- Sequential, non-overlapping token processing (each token seen exactly once per epoch)
- Generate 5 final outputs after training completion

MLHA Architecture:
- Projects K and V to low-dimensional latent space (48 dims)
- Shared across all query heads
- Dramatically reduces parameters vs GQA/MHA
- 75% reduction in K/V parameters

MoE Architecture:
- Multiple expert FFN networks (default: 8 experts)
- Top-K routing (default: top-2 experts per token)
- Load balancing loss to encourage expert diversity
- Sparse activation for efficiency

Data Processing:
- Sequential, non-overlapping batches
- No token repetition within epoch
- Each token processed exactly once per epoch
- Dataset cycles if training steps exceed available batches
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import math
import os
from pathlib import Path
from dataclasses import dataclass
import time
from tqdm import tqdm
import glob
import sys

# Force unbuffered output for proper logging with tee
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# Disable tokenizer parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ============================================================================
# OPTIMIZATION 1: Enable TF32 for Ampere GPUs (CUDA only)
# ============================================================================
if torch.cuda.is_available():
    torch.set_float32_matmul_precision('high')  # Enable TF32 for faster matmul
    # Note: This uses TF32 (TensorFloat-32) on Ampere GPUs for ~8x speedup
    # Falls back to FP32 on older GPUs like Turing (T4)

# ============================================================================
# Device Configuration
# ============================================================================
def get_device_config():
    """
    Intelligently select device and precision settings.

    Returns:
        device: torch device
        use_amp: whether to use automatic mixed precision
        amp_dtype: dtype for mixed precision (float16 for Turing, bfloat16 for Ampere+, float16 for MPS)
        device_name: human-readable device name
    """
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        # Check if GPU supports bfloat16 (Ampere and newer)
        # Turing (T4, RTX 20xx) doesn't support bfloat16, use float16 instead
        compute_capability = torch.cuda.get_device_capability(0)
        supports_bf16 = compute_capability[0] >= 8  # Ampere is compute capability 8.0+
        
        return (
            torch.device("cuda"),
            True,
            torch.bfloat16 if supports_bf16 else torch.float16,
            f"CUDA ({device_name}) - {'BF16' if supports_bf16 else 'FP16'}"
        )
    elif torch.backends.mps.is_available():
        return (
            torch.device("mps"),
            True,
            torch.float16,  # MPS works better with FP16 than BF16
            "Apple Silicon (MPS)"
        )
    else:
        return (
            torch.device("cpu"),
            False,
            torch.float32,
            "CPU"
        )


# ============================================================================
# Model Configuration (Matches SmolLM2-135M exactly)
# ============================================================================
@dataclass
class SmolLM2Config:
    # Core dimensions
    vocab_size: int = 49152
    hidden_size: int = 576
    intermediate_size: int = 1536
    num_hidden_layers: int = 30
    num_attention_heads: int = 9
    num_key_value_heads: int = 3  # Grouped Query Attention
    max_position_embeddings: int = 8192

    # Attention configuration (MLHA only)
    latent_dim: int = 48    # Latent dimension for MLHA (compressed K/V space)

    # Mixture of Experts configuration
    num_experts: int = 4           # Number of expert FFN networks (T4 optimized)
    num_experts_per_tok: int = 2   # Top-K experts to route each token to
    use_moe: bool = True           # Enable MoE (set to False for standard MLP)
    moe_aux_loss_coef: float = 0.01  # Load balancing loss coefficient

    # Architecture details
    rms_norm_eps: float = 1e-5
    rope_theta: float = 100000.0
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.0

    # Training
    initializer_range: float = 0.041666666666666664
    tie_word_embeddings: bool = True

    # Computed
    head_dim: int = None

    def __post_init__(self):
        self.head_dim = self.hidden_size // self.num_attention_heads


# ============================================================================
# RMS Normalization
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


# ============================================================================
# Rotary Position Embeddings (RoPE)
# ============================================================================
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=8192, base=100000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Precompute frequencies
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, seq_len):
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None, :, :], emb.sin()[None, :, :]


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply rotary position embeddings to q and k"""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ============================================================================
# Multi-Latent Head Attention (MLHA) with Flash Attention
# ============================================================================
class MultiLatentHeadAttention(nn.Module):
    """
    Multi-Latent Head Attention (MLHA)

    Key innovation: Projects K and V to a low-dimensional latent space (48 dims)
    that is shared across all query heads, dramatically reducing parameters.

    Architecture:
        - Q: [batch, seq, num_heads * head_dim] = [batch, seq, 576]
        - K: [batch, seq, latent_dim] = [batch, seq, 48]
        - V: [batch, seq, latent_dim] = [batch, seq, 48]
        - Output: [batch, seq, num_heads * latent_dim] = [batch, seq, 432]

    Parameter Reduction vs GQA:
        - GQA K/V: 2 × (576 × 192) = 221,184 params
        - MLHA K/V: 2 × (576 × 48) = 55,296 params
        - Savings: 75% reduction in K/V parameters!
    """
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.latent_dim = config.latent_dim

        # Query projection (unchanged from GQA)
        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=False
        )  # 576 → 576 (331,776 params)

        # Key projection to latent space (MASSIVE reduction)
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.latent_dim,
            bias=False
        )  # 576 → 48 (27,648 params)

        # Value projection to latent space (MASSIVE reduction)
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.latent_dim,
            bias=False
        )  # 576 → 48 (27,648 params)

        # Output projection (adjusted for smaller attention output)
        self.o_proj = nn.Linear(
            self.num_heads * self.latent_dim,  # 9 * 48 = 432
            self.hidden_size,                   # 576
            bias=False
        )  # 432 → 576 (248,832 params)

        self.rotary_emb = RotaryEmbedding(
            self.latent_dim,  # Use latent_dim for RoPE
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta
        )

    def forward(self, hidden_states):
        batch_size, seq_len, _ = hidden_states.shape

        # Project Q, K, V
        q = self.q_proj(hidden_states)  # [batch, seq, 576]
        k = self.k_proj(hidden_states)  # [batch, seq, 48]
        v = self.v_proj(hidden_states)  # [batch, seq, 48]

        # Reshape Q for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)  # [batch, 9, seq, 64]

        # Reshape K and V for latent space
        # Add dimension for broadcasting across all query heads
        k = k.view(batch_size, seq_len, 1, self.latent_dim)
        k = k.transpose(1, 2)  # [batch, 1, seq, 48]

        v = v.view(batch_size, seq_len, 1, self.latent_dim)
        v = v.transpose(1, 2)  # [batch, 1, seq, 48]

        # Apply RoPE to Q and K
        cos, sin = self.rotary_emb(v, seq_len)

        # For Q: only apply RoPE to first latent_dim dimensions
        q_rope = q[..., :self.latent_dim]  # [batch, 9, seq, 48]
        q_rope = (q_rope * cos) + (rotate_half(q_rope) * sin)
        q = torch.cat([q_rope, q[..., self.latent_dim:]], dim=-1)  # [batch, 9, seq, 64]

        # For K: apply RoPE to full latent dimensions
        k = (k * cos) + (rotate_half(k) * sin)

        # Broadcast K and V to all query heads
        k = k.expand(batch_size, self.num_heads, seq_len, self.latent_dim)
        v = v.expand(batch_size, self.num_heads, seq_len, self.latent_dim)

        # Flash Attention with mixed dimensions
        # Q: [batch, 9, seq, 64]
        # K: [batch, 9, seq, 48]
        # V: [batch, 9, seq, 48]
        # Note: scaled_dot_product_attention handles dimension mismatch
        attn_output = F.scaled_dot_product_attention(
            q[..., :self.latent_dim],  # Use only first 48 dims of Q to match K
            k,
            v,
            attn_mask=None,
            dropout_p=self.config.attention_dropout if self.training else 0.0,
            is_causal=True
        )  # [batch, 9, seq, 48]

        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.num_heads * self.latent_dim)
        # [batch, seq, 432]

        attn_output = self.o_proj(attn_output)  # [batch, seq, 576]

        return attn_output


# ============================================================================
# SwiGLU MLP (Standard Feed-Forward Network)
# ============================================================================
class MLP(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x):
        # SwiGLU: gate * up
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


# ============================================================================
# Mixture of Experts (MoE) Layer
# ============================================================================
class MoELayer(nn.Module):
    """
    Mixture of Experts Layer with Top-K Routing

    Each token is routed to top-K experts out of N total experts.
    Only the selected experts are activated (sparse computation).

    Architecture:
        - Router: Linear layer that computes expert scores for each token
        - Experts: Multiple identical MLP networks (SwiGLU)
        - Top-K Gating: Select top-K experts per token
        - Load Balancing: Auxiliary loss to distribute tokens across experts

    Parameters:
        config.num_experts: Total number of expert networks (default: 8)
        config.num_experts_per_tok: Number of experts to activate per token (default: 2)
        config.moe_aux_loss_coef: Weight for load balancing loss (default: 0.01)
    """
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok

        # Router: Projects hidden states to expert scores
        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)

        # Experts: Multiple MLP networks
        self.experts = nn.ModuleList([
            MLP(config) for _ in range(self.num_experts)
        ])

    def forward(self, hidden_states):
        """
        Args:
            hidden_states: [batch_size, seq_len, hidden_size]

        Returns:
            output: [batch_size, seq_len, hidden_size]
            aux_loss: Load balancing loss (scalar)
        """
        batch_size, seq_len, hidden_size = hidden_states.shape

        # Flatten batch and sequence dimensions for routing
        # [batch_size * seq_len, hidden_size]
        hidden_states_flat = hidden_states.view(-1, hidden_size)

        # Router logits: [batch_size * seq_len, num_experts]
        router_logits = self.router(hidden_states_flat)

        # Compute routing probabilities
        router_probs = F.softmax(router_logits, dim=-1)  # [batch_size * seq_len, num_experts]

        # Select top-K experts per token
        # topk_weights: [batch_size * seq_len, num_experts_per_tok]
        # topk_indices: [batch_size * seq_len, num_experts_per_tok]
        topk_weights, topk_indices = torch.topk(router_probs, self.num_experts_per_tok, dim=-1)

        # Normalize the top-K weights to sum to 1
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # Initialize output
        output = torch.zeros_like(hidden_states_flat)

        # Process each expert
        for expert_idx in range(self.num_experts):
            # Find which tokens are routed to this expert
            # expert_mask: [batch_size * seq_len, num_experts_per_tok]
            expert_mask = (topk_indices == expert_idx)

            # Get the weights for this expert
            # expert_weights: [batch_size * seq_len, num_experts_per_tok]
            expert_weights = topk_weights * expert_mask.float()

            # Sum weights across top-K dimension
            # final_weights: [batch_size * seq_len]
            final_weights = expert_weights.sum(dim=-1, keepdim=True)

            # Only process tokens that route to this expert
            if final_weights.sum() > 0:
                # Get expert output for ALL tokens (easier than masking)
                expert_output = self.experts[expert_idx](hidden_states_flat)

                # Weight the expert output and add to final output
                output += expert_output * final_weights

        # Reshape back to original shape
        output = output.view(batch_size, seq_len, hidden_size)

        # Compute load balancing auxiliary loss
        # This encourages uniform distribution of tokens across experts
        aux_loss = self._compute_load_balancing_loss(router_probs)

        return output, aux_loss

    def _compute_load_balancing_loss(self, router_probs):
        """
        Compute load balancing loss to encourage uniform expert utilization.

        Loss = num_experts * sum(f_i * P_i) where:
            f_i = fraction of tokens routed to expert i
            P_i = average routing probability to expert i

        This encourages both:
            1. Uniform token distribution (via f_i)
            2. Uniform routing probabilities (via P_i)
        """
        # router_probs: [batch_size * seq_len, num_experts]
        num_tokens = router_probs.shape[0]

        # Average routing probability per expert: [num_experts]
        mean_router_probs = router_probs.mean(dim=0)

        # Fraction of tokens routing to each expert (based on top-1)
        # Get the expert with highest probability for each token
        top1_indices = router_probs.argmax(dim=-1)  # [batch_size * seq_len]

        # Count how many tokens route to each expert
        expert_counts = torch.bincount(
            top1_indices,
            minlength=self.num_experts
        ).float()  # [num_experts]

        # Fraction of tokens per expert
        token_fractions = expert_counts / num_tokens  # [num_experts]

        # Load balancing loss (encourages uniform distribution)
        aux_loss = self.num_experts * (token_fractions * mean_router_probs).sum()

        return aux_loss


# ============================================================================
# Transformer Decoder Layer (with MLHA + MoE)
# ============================================================================
class DecoderLayer(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.use_moe = config.use_moe
        self.gradient_checkpointing = False

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Use MLHA (Multi-Latent Head Attention)
        self.self_attn = MultiLatentHeadAttention(config)

        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Use MoE or standard MLP
        if config.use_moe:
            self.mlp = MoELayer(config)
        else:
            self.mlp = MLP(config)

    def forward(self, hidden_states):
        # Self-attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states)
        hidden_states = residual + hidden_states

        # MLP/MoE with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

        # Handle MoE auxiliary loss
        if self.use_moe:
            hidden_states, aux_loss = self.mlp(hidden_states)
            hidden_states = residual + hidden_states
            return hidden_states, aux_loss
        else:
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states
            return hidden_states, None
    
    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for this layer"""
        self.gradient_checkpointing = True


# ============================================================================
# SmolLM2 Model (with MoE support)
# ============================================================================
class SmolLM2Model(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.gradient_checkpointing = False

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            DecoderLayer(config) for _ in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids):
        # Embed tokens
        hidden_states = self.embed_tokens(input_ids)

        # Accumulate auxiliary losses from MoE layers
        total_aux_loss = 0.0

        # Apply transformer layers
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                # Use gradient checkpointing to save memory
                hidden_states, aux_loss = torch.utils.checkpoint.checkpoint(
                    layer, hidden_states, use_reentrant=False
                )
            else:
                hidden_states, aux_loss = layer(hidden_states)
            
            if aux_loss is not None:
                total_aux_loss += aux_loss

        # Final normalization
        hidden_states = self.norm(hidden_states)

        return hidden_states, total_aux_loss
    
    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for all layers"""
        self.gradient_checkpointing = True
        for layer in self.layers:
            layer.gradient_checkpointing_enable()


# ============================================================================
# SmolLM2 for Causal LM (with tied embeddings)
# ============================================================================
class SmolLM2ForCausalLM(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.model = SmolLM2Model(config)

        # LM head (will be tied to embeddings)
        if config.tie_word_embeddings:
            self.lm_head = None  # Will use embed_tokens.weight
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, labels=None):
        # Get hidden states from model (with MoE auxiliary loss)
        hidden_states, aux_loss = self.model(input_ids)

        # Compute logits (using tied embeddings)
        if self.config.tie_word_embeddings:
            logits = F.linear(hidden_states, self.model.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden_states)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift for causal LM
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Compute cross-entropy loss
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )

            # Add MoE auxiliary loss if using MoE
            if self.config.use_moe and aux_loss > 0:
                loss = ce_loss + self.config.moe_aux_loss_coef * aux_loss
            else:
                loss = ce_loss

        return logits, loss

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def count_parameters_by_component(self):
        """Count parameters by component for detailed analysis"""
        total = 0
        breakdown = {}

        # Embeddings
        embed_params = sum(p.numel() for p in self.model.embed_tokens.parameters())
        breakdown['embeddings'] = embed_params
        total += embed_params

        # Layers (attention + MLP)
        layer_params = []
        for i, layer in enumerate(self.model.layers):
            attn_params = sum(p.numel() for p in layer.self_attn.parameters())
            mlp_params = sum(p.numel() for p in layer.mlp.parameters())
            norm_params = sum(p.numel() for p in layer.input_layernorm.parameters()) + \
                         sum(p.numel() for p in layer.post_attention_layernorm.parameters())

            layer_total = attn_params + mlp_params + norm_params
            layer_params.append({
                'attention': attn_params,
                'mlp': mlp_params,
                'normalization': norm_params,
                'total': layer_total
            })
            total += layer_total

        breakdown['layers'] = layer_params
        breakdown['total_attention'] = sum(l['attention'] for l in layer_params)
        breakdown['total_mlp'] = sum(l['mlp'] for l in layer_params)
        breakdown['total_normalization'] = sum(l['normalization'] for l in layer_params)

        # Final norm
        final_norm_params = sum(p.numel() for p in self.model.norm.parameters())
        breakdown['final_norm'] = final_norm_params
        total += final_norm_params

        breakdown['total'] = total

        return breakdown


# ============================================================================
# Dataset for input.txt (Sequential, Non-overlapping, Separate)
# ============================================================================
class TextDataset(Dataset):
    """
    Sequential, non-overlapping dataset that processes tokens EXACTLY ONCE.

    Each batch consumes a unique chunk of tokens from the dataset, ensuring:
    - No token overlap between batches
    - Sequential processing of the entire dataset
    - Each token is seen exactly once per epoch
    """
    def __init__(self, file_path, tokenizer, block_size=1024, batch_size=4):
        self.block_size = block_size
        self.batch_size = batch_size
        self.tokenizer = tokenizer

        # Read input.txt
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # Tokenize
        print(f"Tokenizing text from {file_path}...")
        self.data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

        # Calculate number of non-overlapping batches
        # Each batch needs: batch_size × block_size tokens for input
        #                 + batch_size × block_size tokens for targets (shifted by 1)
        # But since targets are just shifted inputs, we need batch_size × block_size + 1 tokens total
        tokens_per_batch = batch_size * block_size

        # We need +1 for the shifted target, so actual tokens consumed per batch
        tokens_consumed_per_batch = tokens_per_batch + 1

        # Calculate how many complete batches we can create
        self.num_batches = (len(self.data) - 1) // tokens_per_batch

        # Store total usable tokens (we'll use data sequentially)
        usable_tokens = self.num_batches * tokens_per_batch + 1
        self.data = self.data[:usable_tokens]

        print(f"\n{'='*80}")
        print(f"Dataset Configuration (Sequential, Non-overlapping)")
        print(f"{'='*80}")
        print(f"Source file: {file_path}")
        print(f"Total characters: {len(text):,}")
        print(f"Total tokens: {len(self.data):,}")
        print(f"Compression ratio: {len(text) / len(self.data):.2f} chars/token")
        print(f"Batch size: {batch_size}")
        print(f"Block size (sequence length): {block_size}")
        print(f"Tokens per batch: {tokens_per_batch}")
        print(f"Number of batches: {self.num_batches:,}")
        print(f"Total tokens used: {len(self.data):,} (no overlap, no repetition)")
        print(f"{'='*80}\n")

    def __len__(self):
        return self.num_batches

    def __getitem__(self, idx):
        """
        Get a batch of non-overlapping sequences.

        Args:
            idx: Batch index (0 to num_batches-1)

        Returns:
            x: Input sequences [batch_size, block_size]
            y: Target sequences [batch_size, block_size] (shifted by 1)
        """
        tokens_per_batch = self.batch_size * self.block_size

        # Calculate starting position (sequential, non-overlapping)
        start_idx = idx * tokens_per_batch

        # Get exactly tokens_per_batch + 1 tokens
        # +1 is needed because targets are shifted by 1 position
        chunk = self.data[start_idx:start_idx + tokens_per_batch + 1]

        # Verify we got the right amount
        if len(chunk) < tokens_per_batch + 1:
            # This should not happen with proper num_batches calculation
            # But handle edge case with padding
            padding = torch.zeros(tokens_per_batch + 1 - len(chunk), dtype=torch.long)
            chunk = torch.cat([chunk, padding])

        # Split into input (x) and target (y)
        # x: tokens[0:tokens_per_batch]
        # y: tokens[1:tokens_per_batch+1] (shifted by 1)
        x = chunk[:-1].view(self.batch_size, self.block_size)
        y = chunk[1:].view(self.batch_size, self.block_size)

        return x, y


# ============================================================================
# Training Configuration
# ============================================================================
@dataclass
class TrainingConfig:
    # Data
    input_file: str = "input.txt"
    block_size: int = 128  # Optimized for T4 16GB VRAM
    model_path: str = "./models/SmolLM2-135M"  # Local path to tokenizer

    # Training (Optimized for 366M model with 4 MoE on 16GB T4 GPU)
    max_steps: int = 10000  # Train for 10000 steps (updated)
    batch_size: int = 4  # Optimized for T4
    gradient_accumulation_steps: int = 8  # Effective batch=32

    # Optimization
    learning_rate: float = 6e-4  # Higher LR for training from scratch
    min_lr: float = 6e-5  # 10% of peak
    warmup_steps: int = 500  # More warmup for scratch training
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Checkpointing & Generation
    checkpoint_dir: str = "checkpoints_scratch"  # Different dir for scratch training
    save_every: int = 100  # Checkpoint every 100 steps (frequent for Spot recovery)
    generate_every: int = 500  # Generate text every 500 steps
    max_checkpoints_to_keep: int = 5  # Keep only last 5 checkpoints to save disk space

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True
    use_gradient_checkpointing: bool = False  # Disabled for 4-MoE model


# ============================================================================
# Checkpoint Management Functions
# ============================================================================
def find_latest_checkpoint(checkpoint_dir):
    """
    Find the most recent checkpoint in the checkpoint directory.
    
    Returns:
        checkpoint_path: Path to latest checkpoint, or None if no checkpoints found
        start_step: Step number to resume from
    """
    if not os.path.exists(checkpoint_dir):
        return None, 0
    
    # Find all checkpoint files
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "checkpoint_step_*.pt"))
    
    if not checkpoints:
        return None, 0
    
    # Sort by step number and get the latest
    def get_step_number(path):
        # Extract step number from "checkpoint_step_1000.pt"
        basename = os.path.basename(path)
        step_str = basename.replace("checkpoint_step_", "").replace(".pt", "")
        return int(step_str)
    
    latest_checkpoint = max(checkpoints, key=get_step_number)
    start_step = get_step_number(latest_checkpoint)
    
    return latest_checkpoint, start_step


def load_checkpoint(checkpoint_path, model, optimizer, device):
    """
    Load model and optimizer state from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optimizer to load state into
        device: Device to load tensors to
    
    Returns:
        start_step: Step number to resume from
        train_config: Training configuration from checkpoint
    """
    print(f"\n{'='*80}")
    print(f"📂 Loading checkpoint from: {checkpoint_path}")
    print(f"{'='*80}")
    
    # PyTorch 2.6+ requires weights_only=False for custom classes
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ Model state loaded")
    
    # Load optimizer state
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print("✓ Optimizer state loaded")
    
    start_step = checkpoint['global_step']
    last_loss = checkpoint.get('loss', 'N/A')
    
    print(f"✓ Resuming from step: {start_step}")
    print(f"✓ Last loss: {last_loss}")
    print(f"{'='*80}\n")
    
    return start_step, checkpoint.get('train_config', None)


def cleanup_old_checkpoints(checkpoint_dir, max_to_keep=5):
    """
    Remove old checkpoints, keeping only the most recent ones.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        max_to_keep: Maximum number of checkpoints to keep
    """
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "checkpoint_step_*.pt"))
    
    if len(checkpoints) <= max_to_keep:
        return
    
    # Sort by step number
    def get_step_number(path):
        basename = os.path.basename(path)
        step_str = basename.replace("checkpoint_step_", "").replace(".pt", "")
        return int(step_str)
    
    checkpoints.sort(key=get_step_number)
    
    # Remove oldest checkpoints
    to_remove = checkpoints[:-max_to_keep]
    for checkpoint_path in to_remove:
        try:
            os.remove(checkpoint_path)
            print(f"🗑️  Removed old checkpoint: {os.path.basename(checkpoint_path)}")
        except Exception as e:
            print(f"⚠️  Failed to remove {checkpoint_path}: {e}")


# ============================================================================
# Text Generation Function
# ============================================================================
def generate_sample_text(model, prompt, tokenizer, device, max_tokens=100, temperature=0.8):
    """Generate sample text to monitor training progress"""
    model.eval()

    # Encode prompt
    context = torch.tensor(tokenizer.encode(prompt), dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        for _ in range(max_tokens):
            # Get predictions (use last 8192 tokens)
            context_window = context[:, -8192:]

            logits, _ = model(context_window)
            logits = logits[:, -1, :] / temperature

            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to context
            context = torch.cat([context, next_token], dim=1)

    # Decode
    generated_text = tokenizer.decode(context[0].cpu().tolist())

    model.train()
    return generated_text


def generate_multiple_outputs(model, tokenizer, device, num_outputs=5, max_tokens=150, temperature=0.8):
    """
    Generate multiple text outputs with different prompts.
    Used at the end of training to showcase model capabilities.
    """
    prompts = [
        "The future of artificial intelligence",
        "Once upon a time in a distant land",
        "In the year 2050, humanity discovered",
        "The most important lesson I learned was",
        "Scientists recently announced a breakthrough in"
    ]

    print("\n" + "=" * 80)
    print("FINAL MODEL OUTPUTS - Generating 5 Samples")
    print("=" * 80)

    outputs = []
    for i, prompt in enumerate(prompts[:num_outputs], 1):
        print(f"\n{'─'*80}")
        print(f"Sample {i}/{num_outputs}")
        print(f"{'─'*80}")
        print(f"Prompt: \"{prompt}\"")
        print(f"{'─'*80}")

        try:
            generated = generate_sample_text(
                model,
                prompt,
                tokenizer,
                device,
                max_tokens=max_tokens,
                temperature=temperature
            )
            print(generated)
            outputs.append({
                'prompt': prompt,
                'generated': generated
            })
        except Exception as e:
            print(f"❌ Generation failed: {e}")
            outputs.append({
                'prompt': prompt,
                'generated': f"ERROR: {e}"
            })

    print("\n" + "=" * 80)

    return outputs




# ============================================================================
# Training Loop
# ============================================================================
def train():
    print("=" * 80)
    print("SmolLM2-135M Training with MLHA + MoE Architecture")
    print("Multi-Latent Head Attention + Mixture of Experts")
    print("=" * 80)

    # Configuration
    model_config = SmolLM2Config()
    train_config = TrainingConfig()
    
    # Create checkpoint directory and setup persistent logging
    os.makedirs(train_config.checkpoint_dir, exist_ok=True)
    
    # Setup persistent log file (append mode for resume support)
    global log_file
    log_file = open(os.path.join(train_config.checkpoint_dir, "training_log.txt"), "a", buffering=1)
    
    def log_message(msg):
        """Write to both console and log file"""
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()
    
    # Make log_message available globally
    globals()['log_message'] = log_message
    
    # Log session start
    log_message(f"\n{'='*80}")
    log_message(f"Training Session Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_message(f"{'='*80}\n")

    # Get device-specific configuration
    device, use_amp, amp_dtype, device_name = get_device_config()
    train_config.device = device
    train_config.use_amp = use_amp

    print(f"\nDevice Configuration:")
    print(f"  Device: {device_name}")
    print(f"  Mixed Precision: {use_amp}")
    if use_amp:
        print(f"  Precision Type: {amp_dtype}")


    print(f"\nLoading tokenizer...")
    
    # Check if local path exists
    local_path = Path(train_config.model_path)
    if local_path.exists() and (local_path / "tokenizer_config.json").exists():
        print(f"  Found local tokenizer at: {train_config.model_path}")
        tokenizer = AutoTokenizer.from_pretrained(train_config.model_path)
    else:
        print(f"  Local path not found: {train_config.model_path}")
        print(f"  Downloading tokenizer from HuggingFace: HuggingFaceTB/SmolLM2-135M")
        
        # Download from HuggingFace
        hf_model_id = "HuggingFaceTB/SmolLM2-135M"
        tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
        
        # Optionally save it locally for future use
        print(f"  Saving tokenizer to: {train_config.model_path}")
        local_path.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(train_config.model_path)
        print(f"  ✓ Tokenizer saved locally for future use")
    
    print(f"Tokenizer loaded: {tokenizer.__class__.__name__}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    # Create model with MLHA + MoE architecture
    print("\nInitializing MLHA + MoE model architecture...")
    print(f"  Attention Type: Multi-Latent Head Attention (MLHA)")
    print(f"  Latent Dimension: {model_config.latent_dim}")
    print(f"  Number of Heads: {model_config.num_attention_heads}")
    print(f"  MoE Enabled: {model_config.use_moe}")
    if model_config.use_moe:
        print(f"  Number of Experts: {model_config.num_experts}")
        print(f"  Experts per Token: {model_config.num_experts_per_tok}")
        print(f"  MoE Aux Loss Coef: {model_config.moe_aux_loss_coef}")

    model = SmolLM2ForCausalLM(model_config)
    print(f"Model parameters: {model.num_parameters():,}")

    # Training from scratch
    print("\n⚙️  Training from scratch (random initialization)")
    print("✓ Model initialized with random weights")

    # Move to device
    model = model.to(device)
    print(f"✓ Model moved to: {device}")
    
    # Enable gradient checkpointing if configured (saves memory)
    if train_config.use_gradient_checkpointing:
        model.model.gradient_checkpointing_enable()
        print("✓ Gradient checkpointing enabled (trades compute for memory)")

    # Load dataset
    print("\nLoading dataset...")
    dataset = TextDataset(
        train_config.input_file,
        tokenizer,
        train_config.block_size,
        train_config.batch_size
    )

    # Create dataloader (optimized for CUDA)
    # Note: num_workers=0 to avoid tokenizer fork warnings and for small datasets
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,  # Use 0 to avoid multiprocessing overhead for small datasets
        pin_memory=True if device.type == "cuda" else False
    )

    # OPTIMIZATION: torch.compile() disabled for T4 compatibility
    # T4 + large model causes compilation to hang
    # You still get Flash Attention, FP16, and other optimizations
    print("\n⚠️  torch.compile() disabled (T4 compatibility)")
    print("   Still using: Flash Attention + FP16 + Fused AdamW\n")

    # Check for existing checkpoints and resume if found
    checkpoint_path, resume_step = find_latest_checkpoint(train_config.checkpoint_dir)
    
    # Optimizer (MPS doesn't support fused optimizers)
    use_fused = device.type == "cuda"  # Only use fused on CUDA
    try:
        if use_fused:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=train_config.learning_rate,
                betas=(train_config.beta1, train_config.beta2),
                weight_decay=train_config.weight_decay,
                fused=True
            )
            print("\nUsing fused AdamW optimizer")
        else:
            raise RuntimeError("Skipping fused optimizer for MPS")
    except:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_config.learning_rate,
            betas=(train_config.beta1, train_config.beta2),
            weight_decay=train_config.weight_decay
        )
        print("\nUsing standard AdamW optimizer (MPS compatible)")
    
    # Load checkpoint if resuming
    start_step = 0
    if checkpoint_path:
        start_step, _ = load_checkpoint(checkpoint_path, model, optimizer, device)
        log_message(f"🔄 Resuming training from step {start_step}")
    else:
        log_message("🆕 Starting fresh training (no checkpoint found)")

    # Learning rate scheduler
    def get_lr(step):
        if step < train_config.warmup_steps:
            return train_config.learning_rate * (step + 1) / train_config.warmup_steps
        elif step > train_config.max_steps:
            return train_config.min_lr
        else:
            decay_ratio = (step - train_config.warmup_steps) / (train_config.max_steps - train_config.warmup_steps)
            coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
            return train_config.min_lr + coeff * (train_config.learning_rate - train_config.min_lr)

    # Training loop
    print("\n" + "=" * 80)
    print("Starting Training")
    print("=" * 80)
    print(f"Max steps: {train_config.max_steps}")
    print(f"Batch size: {train_config.batch_size}")
    print(f"Batches per epoch: {len(dataloader):,}")
    print(f"Gradient accumulation: {train_config.gradient_accumulation_steps}")
    print(f"Effective batch size: {train_config.batch_size * train_config.gradient_accumulation_steps}")
    print(f"Warmup steps: {train_config.warmup_steps}")
    print(f"Checkpoint every: {train_config.save_every} steps")
    print(f"Generate text every: {train_config.generate_every} steps")
    print("=" * 80 + "\n")

    model.train()
    global_step = start_step  # Start from checkpoint if resuming
    optimizer.zero_grad()

    running_loss = 0.0
    log_interval = 10
    micro_batch_count = 0
    
    # Track speed for diagnostics
    step_times = []
    warmup_complete = False

    # Sequential, non-overlapping data processing
    # We'll iterate through the dataset ONCE per epoch, then restart if needed
    print("="*80)
    print("Training Configuration: Sequential, Non-overlapping Data")
    print("="*80)
    print(f"Each token will be processed EXACTLY ONCE per epoch")
    print(f"No overlap between batches - strictly sequential")
    print(f"Dataset will cycle if max_steps exceeds available batches")
    print("="*80 + "\n")

    # Progress bar (disable dynamic output for proper logging with tee)
    pbar = tqdm(total=train_config.max_steps, desc="Training", dynamic_ncols=False, ncols=100)
    
    # If resuming, update progress bar to show correct position
    if start_step > 0:
        pbar.update(start_step)
        pbar.set_postfix({'resumed_from': start_step})

    # Track which batch we're on (for sequential processing)
    epoch = 0
    batch_iterator = iter(dataloader)
    
    # Skip batches if resuming from checkpoint
    if start_step > 0:
        batches_to_skip = start_step * train_config.gradient_accumulation_steps
        log_message(f"⏭️  Skipping {batches_to_skip} batches to resume from step {start_step}...")
        for _ in range(batches_to_skip):
            try:
                next(batch_iterator)
            except StopIteration:
                epoch += 1
                batch_iterator = iter(dataloader)
        log_message(f"✓ Skipped to step {start_step}, ready to continue training\n")

    while global_step < train_config.max_steps:
        try:
            # Get next sequential batch (no shuffling, no overlap)
            x, y = next(batch_iterator)
        except StopIteration:
            # Reached end of dataset, start new epoch
            epoch += 1
            print(f"\n{'='*80}")
            print(f"Completed Epoch {epoch} - Restarting dataset from beginning")
            print(f"{'='*80}\n")
            batch_iterator = iter(dataloader)
            x, y = next(batch_iterator)

        # Remove extra dimension
        x = x.squeeze(0).to(device)
        y = y.squeeze(0).to(device)

        # Mixed precision training
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits, loss = model(x, labels=y)
                loss = loss / train_config.gradient_accumulation_steps
        else:
            logits, loss = model(x, labels=y)
            loss = loss / train_config.gradient_accumulation_steps

        loss.backward()
        batch_loss = loss.item() * train_config.gradient_accumulation_steps
        running_loss += batch_loss
        micro_batch_count += 1

        # Gradient accumulation
        if micro_batch_count % train_config.gradient_accumulation_steps == 0:
            # Track step time
            step_start = time.time()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)

            # Optimizer step
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1
            
            # Calculate step time
            step_time = time.time() - step_start
            step_times.append(step_time)
            
            # Detect warmup completion (after step 20, check if speed improved)
            if global_step == 20 and not warmup_complete:
                avg_time = sum(step_times[-10:]) / 10 if len(step_times) >= 10 else sum(step_times) / len(step_times)
                print(f"\n{'='*80}")
                print(f"🔥 WARMUP CHECK (Step 20)")
                print(f"{'='*80}")
                print(f"Average time per step (last 10): {avg_time:.2f}s")
                print(f"Projected time for 10K steps: {(avg_time * 10000 / 3600):.1f} hours")
                if avg_time < 2.0:
                    print(f"✅ torch.compile() warmup complete! Speed is good.")
                    warmup_complete = True
                else:
                    print(f"⚠️  Still slow - torch.compile() may not be working")
                    print(f"   Expected: <2s/step, Actual: {avg_time:.2f}s/step")
                print(f"{'='*80}\n")

            # Update learning rate
            current_lr = get_lr(global_step)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr

            # Update progress bar
            pbar.update(1)
            pbar.set_postfix({'loss': f'{batch_loss:.4f}', 'lr': f'{current_lr:.2e}'})
            
            # Force flush for tee compatibility
            sys.stdout.flush()

            # Print statistics (with explicit newline for tee)
            if global_step % log_interval == 0:
                avg_loss = running_loss / train_config.gradient_accumulation_steps / log_interval
                log_msg = f"Step {global_step:5d}/{train_config.max_steps} | Loss: {avg_loss:.4f} | LR: {current_lr:.2e}"
                log_message(log_msg)
                sys.stdout.flush()  # Force immediate output
                running_loss = 0.0

            # Save checkpoint every save_every steps
            if global_step % train_config.save_every == 0:
                checkpoint_path = os.path.join(
                    train_config.checkpoint_dir,
                    f"checkpoint_step_{global_step}.pt"
                )

                checkpoint = {
                    'global_step': global_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'model_config': model_config,
                    'train_config': train_config,
                    'loss': batch_loss
                }

                torch.save(checkpoint, checkpoint_path)
                log_message(f"\n✓ Checkpoint saved: {checkpoint_path}")
                
                # Cleanup old checkpoints
                cleanup_old_checkpoints(train_config.checkpoint_dir, train_config.max_checkpoints_to_keep)

            # Generate sample text every generate_every steps
            if global_step % train_config.generate_every == 0:
                print("\n" + "-" * 80)
                print(f"Sample Generation at Step {global_step}:")
                print("-" * 80)

                prompts = [
                    "The future of artificial intelligence",
                    "Once upon a time",
                    "In the beginning",
                    "The quick brown fox"
                ]

                for prompt in prompts:
                    try:
                        generated = generate_sample_text(
                            model,
                            prompt,
                            tokenizer,
                            train_config.device,
                            max_tokens=50,
                            temperature=0.8
                        )
                        print(f"\nPrompt: '{prompt}'")
                        print(f"Output: {generated}")
                    except Exception as e:
                        print(f"Generation failed for prompt '{prompt}': {e}")

                print("\n" + "-" * 80 + "\n")

            # Exit if done
            if global_step >= train_config.max_steps:
                break

    pbar.close()

    # Save final model
    final_path = os.path.join(train_config.checkpoint_dir, "final_model.pt")
    final_checkpoint = {
        'global_step': global_step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'model_config': model_config,
        'train_config': train_config,
        'loss': batch_loss
    }
    torch.save(final_checkpoint, final_path)
    log_message(f"\n✓ Final model saved: {final_path}")

    log_message("\n" + "=" * 80)
    log_message("Training Complete!")
    log_message("=" * 80)

    # Generate 5 final outputs to showcase the trained model
    print("\n" + "=" * 80)
    print("GENERATING FINAL OUTPUTS (5 samples)")
    print("=" * 80)

    final_outputs = generate_multiple_outputs(
        model=model,
        tokenizer=tokenizer,
        device=train_config.device,
        num_outputs=5,
        max_tokens=150,
        temperature=0.8
    )

    # Save final outputs to file
    outputs_file = os.path.join(train_config.checkpoint_dir, "final_outputs.txt")
    with open(outputs_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("FINAL MODEL OUTPUTS AFTER 10,000 TRAINING STEPS\n")
        f.write("="*80 + "\n\n")

        for i, output in enumerate(final_outputs, 1):
            f.write(f"Sample {i}/5\n")
            f.write("─"*80 + "\n")
            f.write(f"Prompt: {output['prompt']}\n")
            f.write("─"*80 + "\n")
            f.write(f"{output['generated']}\n\n")

    log_message(f"\n✓ Final outputs saved to: {outputs_file}")

    log_message("\n" + "=" * 80)
    log_message("ALL TRAINING COMPLETE!")
    log_message("=" * 80)
    log_message(f"Training Session Ended: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Close log file
    log_file.close()


if __name__ == "__main__":
    # Run training with MLHA + MoE architecture
    train()