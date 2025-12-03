# SmolLM2-135M: DeepSeek Variant (MLHA + MoE)

This repository contains an experimental implementation of **SmolLM2-135M** that incorporates advanced architectural features inspired by **DeepSeek-V2/V3**, specifically **Multi-Latent Head Attention (MLHA)** and **Mixture of Experts (MoE)**.

This implementation aims to demonstrate how these advanced techniques can be applied to smaller language models to improve parameter efficiency and training dynamics.

## 🏗️ Architecture Overview

The model retains the base dimensions of SmolLM2-135M but replaces the standard attention and MLP layers with their DeepSeek-inspired counterparts.

```
SmolLM2ForCausalLM(
  (model): SmolLM2Model(
    (embed_tokens): Embedding(49152, 576)
    (layers): ModuleList(
      (0-29): 30 x DecoderLayer(
        (input_layernorm): RMSNorm()
        (self_attn): MultiLatentHeadAttention(
          (q_proj): Linear(in_features=576, out_features=576, bias=False)
          (k_proj): Linear(in_features=576, out_features=48, bias=False)
          (v_proj): Linear(in_features=576, out_features=48, bias=False)
          (o_proj): Linear(in_features=432, out_features=576, bias=False)
          (rotary_emb): RotaryEmbedding()
        )
        (post_attention_layernorm): RMSNorm()
        (mlp): MoELayer(
          (router): Linear(in_features=576, out_features=4, bias=False)
          (experts): ModuleList(
            (0-3): 4 x MLP(
              (gate_proj): Linear(in_features=576, out_features=1536, bias=False)
              (up_proj): Linear(in_features=576, out_features=1536, bias=False)
              (down_proj): Linear(in_features=1536, out_features=576, bias=False)
            )
          )
        )
      )
    )
    (norm): RMSNorm()
  )
)
```

### 1. Multi-Latent Head Attention (MLHA)

**MLHA** replaces the standard Grouped Query Attention (GQA) to dramatically reduce the memory footprint of the Key/Value (KV) cache.

*   **Concept**: Instead of storing full-dimension Key and Value heads, we project them into a highly compressed **latent space**.
*   **Mechanism**:
    1.  **Compression**: The hidden state (576 dim) is projected down to a **latent dimension of 48**.
    2.  **Sharing**: This single latent representation is shared across **all 9 query heads**.
    3.  **RoPE**: Rotary Position Embeddings are applied within this latent space.
*   **Impact**:
    *   **Standard GQA K/V Params**: 2 × (576 × 192) = 221,184
    *   **MLHA K/V Params**: 2 × (576 × 48) = 55,296
    *   **Reduction**: **~75% reduction** in K/V projection parameters.

### 2. Mixture of Experts (MoE)

The standard SwiGLU MLP is replaced by a sparse **Mixture of Experts** layer to scale model capacity efficiently without increasing inference cost.

*   **Experts**: **4** independent expert networks (MLPs).
*   **Routing**: Top-**2** experts are selected for each token.
*   **Sparsity**: Only 2 out of 4 experts are active per token, keeping the computational cost (FLOPs) low.
*   **Load Balancing**: An auxiliary loss is added to the training objective to ensure tokens are distributed evenly across all experts, preventing "expert collapse."

---

## 📊 Technical Specifications

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Base Architecture** | LLaMA-style | Decoder-only Transformer |
| **Hidden Size** | 576 | Embedding dimension |
| **Layers** | 30 | Number of transformer blocks |
| **Attention Heads** | 9 | Number of query heads |
| **Latent Dimension** | **48** | **MLHA compressed dimension** |
| **Experts** | **4** | **Total MoE experts** |
| **Active Experts** | **2** | **Experts per token** |
| **Vocab Size** | 49,152 | Tokenizer vocabulary |
| **Context Length** | 8,192 | Max sequence length |

---

## ⚡ Training Optimizations

This implementation is optimized for training on consumer hardware (e.g., NVIDIA T4, Ampere GPUs) and Apple Silicon.

1.  **TensorFloat32 (TF32)**: Enabled for Ampere+ GPUs to speed up matrix multiplications by ~8x.
2.  **Mixed Precision (BF16/FP16)**:
    *   **BF16**: Used on Ampere+ GPUs for better stability.
    *   **FP16**: Used on Turing (T4) and Apple Silicon (MPS).
3.  **Flash Attention**: Uses `torch.nn.functional.scaled_dot_product_attention` for memory-efficient attention.
4.  **Sequential Data Processing**:
    *   The data loader implements a strict **"seen exactly once"** policy.
    *   Batches are non-overlapping and sequential.
    *   Ensures maximum data efficiency, crucial for training on smaller datasets.

---

## 🚀 Usage

To start training the DeepSeek variant:

```bash
uv run smollm2_deepseek/train_pretrained.py
```

### Configuration
You can modify the `SmolLM2Config` class in `smollm2_deepseek/train_pretrained.py` to adjust hyperparameters:

```python
@dataclass
class SmolLM2Config:
    # ...
    latent_dim: int = 48    # Adjust MLHA compression
    num_experts: int = 4    # Number of experts
    num_experts_per_tok: int = 2   # Active experts
    # ...
```

## 📂 File Structure

*   `smollm2_deepseek/train_pretrained.py`: Main training script containing the MLHA and MoE model definitions.
*   `input.txt`: Training data source.

# Logs

```
================================================================================
SmolLM2-135M Training with MLHA + MoE Architecture
Multi-Latent Head Attention + Mixture of Experts
================================================================================

================================================================================
Training Session Started: 2025-12-03 04:03:54
================================================================================


Device Configuration:
  Device: CUDA (Tesla T4) - FP16
  Mixed Precision: True
  Precision Type: torch.float16

Loading tokenizer...
  Found local tokenizer at: ./models/SmolLM2-135M
Tokenizer loaded: GPT2TokenizerFast
Vocabulary size: 49152

Initializing MLHA + MoE model architecture...
  Attention Type: Multi-Latent Head Attention (MLHA)
  Latent Dimension: 48
  Number of Heads: 9
  MoE Enabled: True
  Number of Experts: 4
  Experts per Token: 2
  MoE Aux Loss Coef: 0.01
Model parameters: 365,997,888

⚙️  Training from scratch (random initialization)
✓ Model initialized with random weights
✓ Model moved to: cuda

Loading dataset...
Tokenizing text from input.txt...

================================================================================
Dataset Configuration (Sequential, Non-overlapping)
================================================================================
Source file: input.txt
Total characters: 1,115,394
Total tokens: 340,993
Compression ratio: 3.27 chars/token
Batch size: 4
Block size (sequence length): 128
Tokens per batch: 512
Number of batches: 666
Total tokens used: 340,993 (no overlap, no repetition)
================================================================================



Using fused AdamW optimizer

================================================================================
📂 Loading checkpoint from: checkpoints_scratch/checkpoint_step_6300.pt
================================================================================
✓ Model state loaded
✓ Optimizer state loaded
✓ Resuming from step: 6300
✓ Last loss: 0.37962090969085693
================================================================================

🔄 Resuming training from step 6300

================================================================================
Starting Training
================================================================================
Max steps: 10000
Batch size: 4
Batches per epoch: 666
Gradient accumulation: 8
Effective batch size: 32
Warmup steps: 500
Checkpoint every: 100 steps
Generate text every: 500 steps
================================================================================

================================================================================
Training Configuration: Sequential, Non-overlapping Data
================================================================================
Each token will be processed EXACTLY ONCE per epoch
No overlap between batches - strictly sequential
Dataset will cycle if max_steps exceeds available batches
================================================================================

Training:  63%|██████████████▍        | 6300/10000 [00:00<00:00, 88671527.52it/s, resumed_from=6300]⏭️  Skipping 50400 batches to resume from step 6300...
✓ Skipped to step 6300, ready to continue training

Training:  63%|█████████████▎       | 6310/10000 [00:25<00:17, 205.14it/s, loss=0.3261, lr=2.37e-04]Step  6310/10000 | Loss: 0.3318 | LR: 2.37e-04
Training:  63%|█████████████▉        | 6320/10000 [00:43<00:50, 72.27it/s, loss=0.3884, lr=2.36e-04]Step  6320/10000 | Loss: 0.3615 | LR: 2.36e-04
Training:  63%|█████████████▉        | 6330/10000 [01:02<02:04, 29.50it/s, loss=0.3533, lr=2.36e-04]Step  6330/10000 | Loss: 0.3576 | LR: 2.36e-04
Training:  63%|█████████████▉        | 6336/10000 [01:14<02:04, 29.50it/s, loss=0.3290, lr=2.35e-04]
================================================================================
Completed Epoch 76 - Restarting dataset from beginning
================================================================================

Training:  63%|█████████████▉        | 6340/10000 [01:21<04:16, 14.30it/s, loss=0.4356, lr=2.35e-04]Step  6340/10000 | Loss: 0.3556 | LR: 2.35e-04
Training:  64%|█████████████▉        | 6350/10000 [01:40<07:42,  7.88it/s, loss=0.3430, lr=2.34e-04]Step  6350/10000 | Loss: 0.3546 | LR: 2.34e-04
Training:  64%|█████████████▉        | 6360/10000 [02:00<19:04,  3.18it/s, loss=0.3506, lr=2.33e-04]Step  6360/10000 | Loss: 0.3538 | LR: 2.33e-04
Training:  64%|████████████▋       | 6370/10000 [02:19<1:18:07,  1.29s/it, loss=0.3617, lr=2.32e-04]Step  6370/10000 | Loss: 0.3527 | LR: 2.32e-04
Training:  64%|████████████▊       | 6380/10000 [02:38<1:52:53,  1.87s/it, loss=0.3988, lr=2.31e-04]Step  6380/10000 | Loss: 0.3532 | LR: 2.31e-04
Training:  64%|████████████▊       | 6390/10000 [02:57<1:52:05,  1.86s/it, loss=0.3534, lr=2.31e-04]Step  6390/10000 | Loss: 0.3439 | LR: 2.31e-04
Training:  64%|████████████▊       | 6400/10000 [03:16<1:51:02,  1.85s/it, loss=0.3595, lr=2.30e-04]Step  6400/10000 | Loss: 0.3553 | LR: 2.30e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_6400.pt
🗑️  Removed old checkpoint: checkpoint_step_5900.pt
Training:  64%|████████████▊       | 6410/10000 [03:51<2:03:18,  2.06s/it, loss=0.3459, lr=2.29e-04]Step  6410/10000 | Loss: 0.3529 | LR: 2.29e-04
Training:  64%|████████████▊       | 6419/10000 [04:08<1:52:45,  1.89s/it, loss=0.3177, lr=2.28e-04]
================================================================================
Completed Epoch 77 - Restarting dataset from beginning
================================================================================

Training:  64%|████████████▊       | 6420/10000 [04:10<1:52:56,  1.89s/it, loss=0.4080, lr=2.28e-04]Step  6420/10000 | Loss: 0.3531 | LR: 2.28e-04
Training:  64%|████████████▊       | 6430/10000 [04:29<1:53:08,  1.90s/it, loss=0.3619, lr=2.27e-04]Step  6430/10000 | Loss: 0.3557 | LR: 2.27e-04
Training:  64%|████████████▉       | 6440/10000 [04:48<1:50:14,  1.86s/it, loss=0.3258, lr=2.26e-04]Step  6440/10000 | Loss: 0.3514 | LR: 2.26e-04
Training:  64%|████████████▉       | 6450/10000 [05:07<1:49:58,  1.86s/it, loss=0.3563, lr=2.26e-04]Step  6450/10000 | Loss: 0.3505 | LR: 2.26e-04
Training:  65%|████████████▉       | 6460/10000 [05:25<1:49:37,  1.86s/it, loss=0.3406, lr=2.25e-04]Step  6460/10000 | Loss: 0.3540 | LR: 2.25e-04
Training:  65%|████████████▉       | 6470/10000 [05:44<1:49:33,  1.86s/it, loss=0.3280, lr=2.24e-04]Step  6470/10000 | Loss: 0.3467 | LR: 2.24e-04
Training:  65%|████████████▉       | 6480/10000 [06:02<1:49:04,  1.86s/it, loss=0.3471, lr=2.23e-04]Step  6480/10000 | Loss: 0.3459 | LR: 2.23e-04
Training:  65%|████████████▉       | 6490/10000 [06:21<1:50:50,  1.89s/it, loss=0.3483, lr=2.22e-04]Step  6490/10000 | Loss: 0.3529 | LR: 2.22e-04
Training:  65%|█████████████       | 6500/10000 [06:40<1:48:43,  1.86s/it, loss=0.3491, lr=2.22e-04]Step  6500/10000 | Loss: 0.3540 | LR: 2.22e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_6500.pt
🗑️  Removed old checkpoint: checkpoint_step_6000.pt

--------------------------------------------------------------------------------
Sample Generation at Step 6500:
--------------------------------------------------------------------------------

Prompt: 'The future of artificial intelligence'
Output: The future of artificial intelligence
 insurrection these of flowers London: you the ofpper
 with damable anger and's.
Y:I most choice sir I good your,And you fororn within Come,
 this piece of. you horizons say is,ad,False

Prompt: 'Once upon a time'
Output: Once upon a time
 shepherdsanilt trophy the- of tiZ,
 fetch hands old, tornearth armoth insuating and trem.
LLIO
H: myurs and little,
 dangerous have been continent
ALBY: that up stand

Prompt: 'In the beginning'
Output: In the beginningFind;
 is to end italien to leave.
VGUC:Sir I go
 you find within? you avoid though.are, falls
 am to least gentle gentle,H: back
 could learn hast spoken to the about ears

Prompt: 'The quick brown fox'
Output: The quick brown fox them and in
'; career nothing for Clarence are Lords Ross and living,That
 shall them Gl Gregory usret. must yourself gentle,Be go us
ALSO
Brah: there no we such factory have sitave
ONTUE

--------------------------------------------------------------------------------

Training:  65%|█████████████       | 6502/10000 [07:14<8:04:55,  8.32s/it, loss=0.3362, lr=2.21e-04]
================================================================================
Completed Epoch 78 - Restarting dataset from beginning
================================================================================

Training:  65%|█████████████       | 6510/10000 [07:29<2:09:52,  2.23s/it, loss=0.3443, lr=2.21e-04]Step  6510/10000 | Loss: 0.3495 | LR: 2.21e-04
Training:  65%|█████████████       | 6520/10000 [07:48<1:47:57,  1.86s/it, loss=0.3736, lr=2.20e-04]Step  6520/10000 | Loss: 0.3503 | LR: 2.20e-04
Training:  65%|█████████████       | 6530/10000 [08:06<1:46:24,  1.84s/it, loss=0.3187, lr=2.19e-04]Step  6530/10000 | Loss: 0.3494 | LR: 2.19e-04
Training:  65%|█████████████       | 6540/10000 [08:25<1:46:25,  1.85s/it, loss=0.3349, lr=2.18e-04]Step  6540/10000 | Loss: 0.3526 | LR: 2.18e-04
Training:  66%|█████████████       | 6550/10000 [08:43<1:45:43,  1.84s/it, loss=0.3505, lr=2.17e-04]Step  6550/10000 | Loss: 0.3493 | LR: 2.17e-04
Training:  66%|█████████████       | 6560/10000 [09:01<1:45:19,  1.84s/it, loss=0.3442, lr=2.17e-04]Step  6560/10000 | Loss: 0.3441 | LR: 2.17e-04
Training:  66%|█████████████▏      | 6570/10000 [09:20<1:45:08,  1.84s/it, loss=0.3651, lr=2.16e-04]Step  6570/10000 | Loss: 0.3524 | LR: 2.16e-04
Training:  66%|█████████████▏      | 6580/10000 [09:38<1:44:53,  1.84s/it, loss=0.3650, lr=2.15e-04]Step  6580/10000 | Loss: 0.3517 | LR: 2.15e-04
Training:  66%|█████████████▏      | 6586/10000 [09:49<1:45:32,  1.85s/it, loss=0.3378, lr=2.15e-04]
================================================================================
Completed Epoch 79 - Restarting dataset from beginning
================================================================================

Training:  66%|█████████████▏      | 6590/10000 [09:57<1:44:40,  1.84s/it, loss=0.3213, lr=2.14e-04]Step  6590/10000 | Loss: 0.3462 | LR: 2.14e-04
Training:  66%|█████████████▏      | 6600/10000 [10:15<1:44:09,  1.84s/it, loss=0.3282, lr=2.13e-04]Step  6600/10000 | Loss: 0.3499 | LR: 2.13e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_6600.pt
🗑️  Removed old checkpoint: checkpoint_step_6100.pt
Training:  66%|█████████████▏      | 6610/10000 [10:51<1:56:05,  2.05s/it, loss=0.3476, lr=2.13e-04]Step  6610/10000 | Loss: 0.3487 | LR: 2.13e-04
Training:  66%|█████████████▏      | 6620/10000 [11:09<1:43:56,  1.85s/it, loss=0.3570, lr=2.12e-04]Step  6620/10000 | Loss: 0.3469 | LR: 2.12e-04
Training:  66%|█████████████▎      | 6630/10000 [11:28<1:45:06,  1.87s/it, loss=0.3354, lr=2.11e-04]Step  6630/10000 | Loss: 0.3495 | LR: 2.11e-04
Training:  66%|█████████████▎      | 6640/10000 [11:46<1:43:02,  1.84s/it, loss=0.3292, lr=2.10e-04]Step  6640/10000 | Loss: 0.3416 | LR: 2.10e-04
Training:  66%|█████████████▎      | 6650/10000 [12:05<1:42:45,  1.84s/it, loss=0.3488, lr=2.09e-04]Step  6650/10000 | Loss: 0.3450 | LR: 2.09e-04
Training:  67%|█████████████▎      | 6660/10000 [12:23<1:42:21,  1.84s/it, loss=0.3700, lr=2.09e-04]Step  6660/10000 | Loss: 0.3478 | LR: 2.09e-04
Training:  67%|█████████████▎      | 6669/10000 [12:40<1:42:12,  1.84s/it, loss=0.3336, lr=2.08e-04]
================================================================================
Completed Epoch 80 - Restarting dataset from beginning
================================================================================

Training:  67%|█████████████▎      | 6670/10000 [12:41<1:42:07,  1.84s/it, loss=0.3496, lr=2.08e-04]Step  6670/10000 | Loss: 0.3484 | LR: 2.08e-04
Training:  67%|█████████████▎      | 6680/10000 [13:00<1:43:00,  1.86s/it, loss=0.3334, lr=2.07e-04]Step  6680/10000 | Loss: 0.3486 | LR: 2.07e-04
Training:  67%|█████████████▍      | 6690/10000 [13:18<1:41:28,  1.84s/it, loss=0.3215, lr=2.06e-04]Step  6690/10000 | Loss: 0.3474 | LR: 2.06e-04
Training:  67%|█████████████▍      | 6700/10000 [13:37<1:41:13,  1.84s/it, loss=0.3482, lr=2.05e-04]Step  6700/10000 | Loss: 0.3461 | LR: 2.05e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_6700.pt
🗑️  Removed old checkpoint: checkpoint_step_6200.pt
Training:  67%|█████████████▍      | 6710/10000 [14:13<1:56:12,  2.12s/it, loss=0.3462, lr=2.05e-04]Step  6710/10000 | Loss: 0.3491 | LR: 2.05e-04
Training:  67%|█████████████▍      | 6720/10000 [14:32<1:43:11,  1.89s/it, loss=0.3412, lr=2.04e-04]Step  6720/10000 | Loss: 0.3445 | LR: 2.04e-04
Training:  67%|█████████████▍      | 6730/10000 [14:51<1:45:55,  1.94s/it, loss=0.3333, lr=2.03e-04]Step  6730/10000 | Loss: 0.3426 | LR: 2.03e-04
Training:  67%|█████████████▍      | 6740/10000 [15:11<1:43:30,  1.91s/it, loss=0.3262, lr=2.02e-04]Step  6740/10000 | Loss: 0.3467 | LR: 2.02e-04
Training:  68%|█████████████▌      | 6750/10000 [15:30<1:43:09,  1.90s/it, loss=0.3506, lr=2.01e-04]Step  6750/10000 | Loss: 0.3469 | LR: 2.01e-04
Training:  68%|█████████████▌      | 6752/10000 [15:33<1:43:08,  1.91s/it, loss=0.3159, lr=2.01e-04]
================================================================================
Completed Epoch 81 - Restarting dataset from beginning
================================================================================

Training:  68%|█████████████▌      | 6760/10000 [15:49<1:43:05,  1.91s/it, loss=0.3567, lr=2.01e-04]Step  6760/10000 | Loss: 0.3456 | LR: 2.01e-04
Training:  68%|█████████████▌      | 6770/10000 [16:08<1:44:23,  1.94s/it, loss=0.3519, lr=2.00e-04]Step  6770/10000 | Loss: 0.3469 | LR: 2.00e-04
Training:  68%|█████████████▌      | 6780/10000 [16:27<1:42:34,  1.91s/it, loss=0.3473, lr=1.99e-04]Step  6780/10000 | Loss: 0.3436 | LR: 1.99e-04
Training:  68%|█████████████▌      | 6790/10000 [16:46<1:42:28,  1.92s/it, loss=0.3414, lr=1.98e-04]Step  6790/10000 | Loss: 0.3467 | LR: 1.98e-04
Training:  68%|█████████████▌      | 6800/10000 [17:05<1:41:55,  1.91s/it, loss=0.3650, lr=1.98e-04]Step  6800/10000 | Loss: 0.3432 | LR: 1.98e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_6800.pt
🗑️  Removed old checkpoint: checkpoint_step_6300.pt
Training:  68%|█████████████▌      | 6810/10000 [17:42<1:53:03,  2.13s/it, loss=0.3366, lr=1.97e-04]Step  6810/10000 | Loss: 0.3436 | LR: 1.97e-04
Training:  68%|█████████████▋      | 6820/10000 [18:01<1:42:01,  1.92s/it, loss=0.3272, lr=1.96e-04]Step  6820/10000 | Loss: 0.3457 | LR: 1.96e-04
Training:  68%|█████████████▋      | 6830/10000 [18:20<1:41:25,  1.92s/it, loss=0.3606, lr=1.95e-04]Step  6830/10000 | Loss: 0.3463 | LR: 1.95e-04
Training:  68%|█████████████▋      | 6835/10000 [18:30<1:40:31,  1.91s/it, loss=0.3281, lr=1.95e-04]
================================================================================
Completed Epoch 82 - Restarting dataset from beginning
================================================================================

Training:  68%|█████████████▋      | 6840/10000 [18:39<1:41:07,  1.92s/it, loss=0.3305, lr=1.94e-04]Step  6840/10000 | Loss: 0.3411 | LR: 1.94e-04
Training:  68%|█████████████▋      | 6850/10000 [18:59<1:40:48,  1.92s/it, loss=0.3546, lr=1.94e-04]Step  6850/10000 | Loss: 0.3452 | LR: 1.94e-04
Training:  69%|█████████████▋      | 6860/10000 [19:18<1:40:40,  1.92s/it, loss=0.3293, lr=1.93e-04]Step  6860/10000 | Loss: 0.3450 | LR: 1.93e-04
Training:  69%|█████████████▋      | 6870/10000 [19:37<1:41:07,  1.94s/it, loss=0.3301, lr=1.92e-04]Step  6870/10000 | Loss: 0.3446 | LR: 1.92e-04
Training:  69%|█████████████▊      | 6880/10000 [19:56<1:37:29,  1.87s/it, loss=0.3308, lr=1.91e-04]Step  6880/10000 | Loss: 0.3455 | LR: 1.91e-04
Training:  69%|█████████████▊      | 6890/10000 [20:15<1:37:33,  1.88s/it, loss=0.3786, lr=1.91e-04]Step  6890/10000 | Loss: 0.3415 | LR: 1.91e-04
Training:  69%|█████████████▊      | 6900/10000 [20:34<1:37:01,  1.88s/it, loss=0.3551, lr=1.90e-04]Step  6900/10000 | Loss: 0.3417 | LR: 1.90e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_6900.pt
🗑️  Removed old checkpoint: checkpoint_step_6400.pt
Training:  69%|█████████████▊      | 6910/10000 [21:10<1:47:28,  2.09s/it, loss=0.3684, lr=1.89e-04]Step  6910/10000 | Loss: 0.3441 | LR: 1.89e-04
Training:  69%|█████████████▊      | 6919/10000 [21:27<1:36:20,  1.88s/it, loss=0.3289, lr=1.88e-04]
================================================================================
Completed Epoch 83 - Restarting dataset from beginning
================================================================================

Training:  69%|█████████████▊      | 6920/10000 [21:29<1:36:25,  1.88s/it, loss=0.3700, lr=1.88e-04]Step  6920/10000 | Loss: 0.3442 | LR: 1.88e-04
Training:  69%|█████████████▊      | 6930/10000 [21:48<1:35:59,  1.88s/it, loss=0.3638, lr=1.88e-04]Step  6930/10000 | Loss: 0.3461 | LR: 1.88e-04
Training:  69%|█████████████▉      | 6940/10000 [22:06<1:35:17,  1.87s/it, loss=0.3204, lr=1.87e-04]Step  6940/10000 | Loss: 0.3435 | LR: 1.87e-04
Training:  70%|█████████████▉      | 6950/10000 [22:25<1:35:04,  1.87s/it, loss=0.3493, lr=1.86e-04]Step  6950/10000 | Loss: 0.3459 | LR: 1.86e-04
Training:  70%|█████████████▉      | 6960/10000 [22:44<1:35:11,  1.88s/it, loss=0.3417, lr=1.85e-04]Step  6960/10000 | Loss: 0.3455 | LR: 1.85e-04
Training:  70%|█████████████▉      | 6970/10000 [23:03<1:34:36,  1.87s/it, loss=0.3597, lr=1.85e-04]Step  6970/10000 | Loss: 0.3414 | LR: 1.85e-04
Training:  70%|█████████████▉      | 6980/10000 [23:21<1:34:22,  1.88s/it, loss=0.3490, lr=1.84e-04]Step  6980/10000 | Loss: 0.3398 | LR: 1.84e-04
Training:  70%|█████████████▉      | 6990/10000 [23:40<1:33:54,  1.87s/it, loss=0.3397, lr=1.83e-04]Step  6990/10000 | Loss: 0.3435 | LR: 1.83e-04
Training:  70%|██████████████      | 7000/10000 [23:59<1:33:31,  1.87s/it, loss=0.3530, lr=1.82e-04]Step  7000/10000 | Loss: 0.3439 | LR: 1.82e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_7000.pt
🗑️  Removed old checkpoint: checkpoint_step_6500.pt

--------------------------------------------------------------------------------
Sample Generation at Step 7000:
--------------------------------------------------------------------------------

Prompt: 'The future of artificial intelligence'
Output: The future of artificial intelligence
 weapons nothing for, speak: as give like king
 terror the, to, revel, my.
orde hour if deadly to considered I' to,
 my is my, was bare- virtues:
 theserug confisc! father me

Prompt: 'Once upon a time'
Output: Once upon a time
ore twoYet Iin office a on a µm Iade must,Thoughtwar by in sleep
: yet thou pay casualties son' acknowledge, thy of
 foxes with cuff, parous be humane in
 Pierce it feel vengeance her st

Prompt: 'In the beginning'
Output: In the beginning of fell.
 is gentle the I to myvery thereason.
 towns my,, I you my,What the?What warrant warrantch?
 allaste it you to advancement I out
an myman. shall for this we follow

Prompt: 'The quick brown fox'
Output: The quick brown fox them divers
Signs.
First I Dev upon cheek nothing honours which
ch him my is and he his did him; if please
 as air the mal he him
 gains strike him anddedFirst me yet warmle
 Earl Wilhire the

--------------------------------------------------------------------------------

Training:  70%|██████████████      | 7002/10000 [24:33<6:56:51,  8.34s/it, loss=0.3173, lr=1.82e-04]
================================================================================
Completed Epoch 84 - Restarting dataset from beginning
================================================================================

Training:  70%|██████████████      | 7010/10000 [24:48<1:51:54,  2.25s/it, loss=0.3369, lr=1.82e-04]Step  7010/10000 | Loss: 0.3396 | LR: 1.82e-04
Training:  70%|██████████████      | 7020/10000 [25:07<1:33:18,  1.88s/it, loss=0.3258, lr=1.81e-04]Step  7020/10000 | Loss: 0.3483 | LR: 1.81e-04
Training:  70%|██████████████      | 7030/10000 [25:26<1:32:28,  1.87s/it, loss=0.3282, lr=1.80e-04]Step  7030/10000 | Loss: 0.3435 | LR: 1.80e-04
Training:  70%|██████████████      | 7040/10000 [25:44<1:32:13,  1.87s/it, loss=0.3450, lr=1.79e-04]Step  7040/10000 | Loss: 0.3425 | LR: 1.79e-04
Training:  70%|██████████████      | 7050/10000 [26:03<1:33:29,  1.90s/it, loss=0.3290, lr=1.79e-04]Step  7050/10000 | Loss: 0.3405 | LR: 1.79e-04
Training:  71%|██████████████      | 7060/10000 [26:22<1:31:35,  1.87s/it, loss=0.3457, lr=1.78e-04]Step  7060/10000 | Loss: 0.3392 | LR: 1.78e-04
Training:  71%|██████████████▏     | 7070/10000 [26:41<1:31:23,  1.87s/it, loss=0.3507, lr=1.77e-04]Step  7070/10000 | Loss: 0.3435 | LR: 1.77e-04
Training:  71%|██████████████▏     | 7080/10000 [26:59<1:30:58,  1.87s/it, loss=0.3333, lr=1.76e-04]Step  7080/10000 | Loss: 0.3416 | LR: 1.76e-04
Training:  71%|██████████████▏     | 7085/10000 [27:09<1:31:00,  1.87s/it, loss=0.3160, lr=1.76e-04]
================================================================================
Completed Epoch 85 - Restarting dataset from beginning
================================================================================

Training:  71%|██████████████▏     | 7090/10000 [27:18<1:30:48,  1.87s/it, loss=0.3399, lr=1.76e-04]Step  7090/10000 | Loss: 0.3409 | LR: 1.76e-04
Training:  71%|██████████████▏     | 7100/10000 [27:37<1:31:28,  1.89s/it, loss=0.3346, lr=1.75e-04]Step  7100/10000 | Loss: 0.3431 | LR: 1.75e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_7100.pt
🗑️  Removed old checkpoint: checkpoint_step_6600.pt
Training:  71%|██████████████▏     | 7110/10000 [28:13<1:40:16,  2.08s/it, loss=0.3538, lr=1.74e-04]Step  7110/10000 | Loss: 0.3418 | LR: 1.74e-04
Training:  71%|██████████████▏     | 7120/10000 [28:32<1:29:58,  1.87s/it, loss=0.3391, lr=1.73e-04]Step  7120/10000 | Loss: 0.3409 | LR: 1.73e-04
Training:  71%|██████████████▎     | 7130/10000 [28:50<1:29:20,  1.87s/it, loss=0.3148, lr=1.73e-04]Step  7130/10000 | Loss: 0.3439 | LR: 1.73e-04
Training:  71%|██████████████▎     | 7140/10000 [29:09<1:29:16,  1.87s/it, loss=0.3441, lr=1.72e-04]Step  7140/10000 | Loss: 0.3383 | LR: 1.72e-04
Training:  72%|██████████████▎     | 7150/10000 [29:28<1:29:34,  1.89s/it, loss=0.3389, lr=1.71e-04]Step  7150/10000 | Loss: 0.3409 | LR: 1.71e-04
Training:  72%|██████████████▎     | 7160/10000 [29:47<1:29:08,  1.88s/it, loss=0.3398, lr=1.71e-04]Step  7160/10000 | Loss: 0.3411 | LR: 1.71e-04
Training:  72%|██████████████▎     | 7168/10000 [30:02<1:29:32,  1.90s/it, loss=0.3303, lr=1.70e-04]
================================================================================
Completed Epoch 86 - Restarting dataset from beginning
================================================================================

Training:  72%|██████████████▎     | 7170/10000 [30:06<1:29:32,  1.90s/it, loss=0.3074, lr=1.70e-04]Step  7170/10000 | Loss: 0.3410 | LR: 1.70e-04
Training:  72%|██████████████▎     | 7180/10000 [30:25<1:30:01,  1.92s/it, loss=0.3301, lr=1.69e-04]Step  7180/10000 | Loss: 0.3446 | LR: 1.69e-04
Training:  72%|██████████████▍     | 7190/10000 [30:44<1:30:11,  1.93s/it, loss=0.3446, lr=1.68e-04]Step  7190/10000 | Loss: 0.3389 | LR: 1.68e-04
Training:  72%|██████████████▍     | 7200/10000 [31:03<1:28:40,  1.90s/it, loss=0.3509, lr=1.68e-04]Step  7200/10000 | Loss: 0.3399 | LR: 1.68e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_7200.pt
🗑️  Removed old checkpoint: checkpoint_step_6700.pt
Training:  72%|██████████████▍     | 7210/10000 [31:39<1:37:28,  2.10s/it, loss=0.3347, lr=1.67e-04]Step  7210/10000 | Loss: 0.3403 | LR: 1.67e-04
Training:  72%|██████████████▍     | 7220/10000 [31:58<1:27:33,  1.89s/it, loss=0.3208, lr=1.66e-04]Step  7220/10000 | Loss: 0.3392 | LR: 1.66e-04
Training:  72%|██████████████▍     | 7230/10000 [32:17<1:26:36,  1.88s/it, loss=0.3496, lr=1.66e-04]Step  7230/10000 | Loss: 0.3372 | LR: 1.66e-04
Training:  72%|██████████████▍     | 7240/10000 [32:36<1:27:26,  1.90s/it, loss=0.3268, lr=1.65e-04]Step  7240/10000 | Loss: 0.3418 | LR: 1.65e-04
Training:  72%|██████████████▌     | 7250/10000 [32:55<1:26:49,  1.89s/it, loss=0.3321, lr=1.64e-04]Step  7250/10000 | Loss: 0.3412 | LR: 1.64e-04
Training:  73%|██████████████▌     | 7252/10000 [32:59<1:26:25,  1.89s/it, loss=0.3272, lr=1.64e-04]
================================================================================
Completed Epoch 87 - Restarting dataset from beginning
================================================================================

Training:  73%|██████████████▌     | 7260/10000 [33:14<1:25:50,  1.88s/it, loss=0.3245, lr=1.63e-04]Step  7260/10000 | Loss: 0.3374 | LR: 1.63e-04
Training:  73%|██████████████▌     | 7270/10000 [33:32<1:25:35,  1.88s/it, loss=0.3272, lr=1.63e-04]Step  7270/10000 | Loss: 0.3416 | LR: 1.63e-04
Training:  73%|██████████████▌     | 7280/10000 [33:51<1:24:56,  1.87s/it, loss=0.3906, lr=1.62e-04]Step  7280/10000 | Loss: 0.3385 | LR: 1.62e-04
Training:  73%|██████████████▌     | 7290/10000 [34:10<1:25:27,  1.89s/it, loss=0.3454, lr=1.61e-04]Step  7290/10000 | Loss: 0.3418 | LR: 1.61e-04
Training:  73%|██████████████▌     | 7300/10000 [34:29<1:24:41,  1.88s/it, loss=0.3230, lr=1.61e-04]Step  7300/10000 | Loss: 0.3387 | LR: 1.61e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_7300.pt
🗑️  Removed old checkpoint: checkpoint_step_6800.pt
Training:  73%|██████████████▌     | 7310/10000 [35:05<1:34:10,  2.10s/it, loss=0.3380, lr=1.60e-04]Step  7310/10000 | Loss: 0.3379 | LR: 1.60e-04
Training:  73%|██████████████▋     | 7320/10000 [35:24<1:24:07,  1.88s/it, loss=0.3327, lr=1.59e-04]Step  7320/10000 | Loss: 0.3413 | LR: 1.59e-04
Training:  73%|██████████████▋     | 7330/10000 [35:42<1:23:35,  1.88s/it, loss=0.3136, lr=1.59e-04]Step  7330/10000 | Loss: 0.3410 | LR: 1.59e-04
Training:  73%|██████████████▋     | 7335/10000 [35:52<1:23:50,  1.89s/it, loss=0.3200, lr=1.58e-04]
================================================================================
Completed Epoch 88 - Restarting dataset from beginning
================================================================================

Training:  73%|██████████████▋     | 7340/10000 [36:01<1:23:11,  1.88s/it, loss=0.3619, lr=1.58e-04]Step  7340/10000 | Loss: 0.3384 | LR: 1.58e-04
Training:  74%|██████████████▋     | 7350/10000 [36:20<1:22:50,  1.88s/it, loss=0.3543, lr=1.57e-04]Step  7350/10000 | Loss: 0.3405 | LR: 1.57e-04
Training:  74%|██████████████▋     | 7360/10000 [36:39<1:22:43,  1.88s/it, loss=0.3045, lr=1.57e-04]Step  7360/10000 | Loss: 0.3374 | LR: 1.57e-04
Training:  74%|██████████████▋     | 7370/10000 [36:58<1:22:17,  1.88s/it, loss=0.3225, lr=1.56e-04]Step  7370/10000 | Loss: 0.3373 | LR: 1.56e-04
Training:  74%|██████████████▊     | 7380/10000 [37:16<1:21:55,  1.88s/it, loss=0.3473, lr=1.55e-04]Step  7380/10000 | Loss: 0.3402 | LR: 1.55e-04
Training:  74%|██████████████▊     | 7390/10000 [37:35<1:21:45,  1.88s/it, loss=0.3245, lr=1.54e-04]Step  7390/10000 | Loss: 0.3358 | LR: 1.54e-04
Training:  74%|██████████████▊     | 7400/10000 [37:54<1:21:28,  1.88s/it, loss=0.3460, lr=1.54e-04]Step  7400/10000 | Loss: 0.3398 | LR: 1.54e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_7400.pt
🗑️  Removed old checkpoint: checkpoint_step_6900.pt
Training:  74%|██████████████▊     | 7410/10000 [38:30<1:29:46,  2.08s/it, loss=0.3532, lr=1.53e-04]Step  7410/10000 | Loss: 0.3394 | LR: 1.53e-04
Training:  74%|██████████████▊     | 7418/10000 [38:45<1:21:17,  1.89s/it, loss=0.3130, lr=1.53e-04]
================================================================================
Completed Epoch 89 - Restarting dataset from beginning
================================================================================

Training:  74%|██████████████▊     | 7420/10000 [38:48<1:21:00,  1.88s/it, loss=0.3352, lr=1.52e-04]Step  7420/10000 | Loss: 0.3396 | LR: 1.52e-04
Training:  74%|██████████████▊     | 7430/10000 [39:07<1:20:52,  1.89s/it, loss=0.3419, lr=1.52e-04]Step  7430/10000 | Loss: 0.3402 | LR: 1.52e-04
Training:  74%|██████████████▉     | 7440/10000 [39:26<1:20:05,  1.88s/it, loss=0.3473, lr=1.51e-04]Step  7440/10000 | Loss: 0.3372 | LR: 1.51e-04
Training:  74%|██████████████▉     | 7450/10000 [39:45<1:19:45,  1.88s/it, loss=0.3626, lr=1.50e-04]Step  7450/10000 | Loss: 0.3395 | LR: 1.50e-04
Training:  75%|██████████████▉     | 7460/10000 [40:04<1:19:29,  1.88s/it, loss=0.3313, lr=1.50e-04]Step  7460/10000 | Loss: 0.3385 | LR: 1.50e-04
Training:  75%|██████████████▉     | 7470/10000 [40:22<1:19:04,  1.88s/it, loss=0.3302, lr=1.49e-04]Step  7470/10000 | Loss: 0.3373 | LR: 1.49e-04
Training:  75%|██████████████▉     | 7480/10000 [40:41<1:18:50,  1.88s/it, loss=0.3265, lr=1.48e-04]Step  7480/10000 | Loss: 0.3353 | LR: 1.48e-04
Training:  75%|██████████████▉     | 7490/10000 [41:00<1:18:30,  1.88s/it, loss=0.3675, lr=1.48e-04]Step  7490/10000 | Loss: 0.3407 | LR: 1.48e-04
Training:  75%|███████████████     | 7500/10000 [41:19<1:18:16,  1.88s/it, loss=0.3177, lr=1.47e-04]Step  7500/10000 | Loss: 0.3394 | LR: 1.47e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_7500.pt
🗑️  Removed old checkpoint: checkpoint_step_7000.pt

--------------------------------------------------------------------------------
Sample Generation at Step 7500:
--------------------------------------------------------------------------------

Prompt: 'The future of artificial intelligence'
Output: The future of artificial intelligence of in and,The of
er heard speak mistress Apoll theowlaux,
 we come tra to counter sleep which' coron.
Kceam now stretchm yourquestions'd,landerier ofety himself to:
 delight pass thieves rob

Prompt: 'Once upon a time'
Output: Once upon a time
's body a woman maid once on sovereignge
re Romeo thee; had have eyes widowsrow, money thee
 flower in tenderrant bos, my heart done God
 shall mine. if thing, there no sir trialsAs
,lander venom

Prompt: 'In the beginning'
Output: In the beginning of fell.
 is betixt and Let shall the to that soldier word
 ever upon: and I send send fashion thee
yman mercy true think our way was intoposable
 strange.
AOLNTHBERAND

Well:

Prompt: 'The quick brown fox'
Output: The quick brown fox them and: same to
 br,'oth.
CLEEN:EMIA
Even I fringe yourness do.
 tunesWhich are all h d with to,
 be moon him Ins:No my Camb men
ione is life and on

--------------------------------------------------------------------------------

Training:  75%|███████████████     | 7501/10000 [41:51<7:36:20, 10.96s/it, loss=0.3270, lr=1.47e-04]
================================================================================
Completed Epoch 90 - Restarting dataset from beginning
================================================================================

Training:  75%|███████████████     | 7510/10000 [42:08<1:33:09,  2.24s/it, loss=0.3499, lr=1.46e-04]Step  7510/10000 | Loss: 0.3393 | LR: 1.46e-04
Training:  75%|███████████████     | 7520/10000 [42:27<1:18:22,  1.90s/it, loss=0.3256, lr=1.46e-04]Step  7520/10000 | Loss: 0.3384 | LR: 1.46e-04
Training:  75%|███████████████     | 7530/10000 [42:45<1:17:14,  1.88s/it, loss=0.3307, lr=1.45e-04]Step  7530/10000 | Loss: 0.3372 | LR: 1.45e-04
Training:  75%|███████████████     | 7540/10000 [43:04<1:16:56,  1.88s/it, loss=0.3198, lr=1.45e-04]Step  7540/10000 | Loss: 0.3405 | LR: 1.45e-04
Training:  76%|███████████████     | 7550/10000 [43:23<1:16:40,  1.88s/it, loss=0.3446, lr=1.44e-04]Step  7550/10000 | Loss: 0.3365 | LR: 1.44e-04
Training:  76%|███████████████     | 7560/10000 [43:42<1:16:16,  1.88s/it, loss=0.3872, lr=1.43e-04]Step  7560/10000 | Loss: 0.3345 | LR: 1.43e-04
Training:  76%|███████████████▏    | 7570/10000 [44:01<1:16:07,  1.88s/it, loss=0.3513, lr=1.43e-04]Step  7570/10000 | Loss: 0.3409 | LR: 1.43e-04
Training:  76%|███████████████▏    | 7580/10000 [44:19<1:15:42,  1.88s/it, loss=0.3419, lr=1.42e-04]Step  7580/10000 | Loss: 0.3365 | LR: 1.42e-04
Training:  76%|███████████████▏    | 7585/10000 [44:29<1:15:43,  1.88s/it, loss=0.3262, lr=1.42e-04]
================================================================================
Completed Epoch 91 - Restarting dataset from beginning
================================================================================

Training:  76%|███████████████▏    | 7590/10000 [44:38<1:15:38,  1.88s/it, loss=0.3494, lr=1.41e-04]Step  7590/10000 | Loss: 0.3371 | LR: 1.41e-04
Training:  76%|███████████████▏    | 7600/10000 [44:57<1:14:59,  1.87s/it, loss=0.3543, lr=1.41e-04]Step  7600/10000 | Loss: 0.3490 | LR: 1.41e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_7600.pt
🗑️  Removed old checkpoint: checkpoint_step_7100.pt
Training:  76%|███████████████▏    | 7610/10000 [45:33<1:24:42,  2.13s/it, loss=0.3179, lr=1.40e-04]Step  7610/10000 | Loss: 0.3355 | LR: 1.40e-04
Training:  76%|███████████████▏    | 7620/10000 [45:52<1:14:39,  1.88s/it, loss=0.3296, lr=1.39e-04]Step  7620/10000 | Loss: 0.3355 | LR: 1.39e-04
Training:  76%|███████████████▎    | 7630/10000 [46:11<1:14:04,  1.88s/it, loss=0.3297, lr=1.39e-04]Step  7630/10000 | Loss: 0.3360 | LR: 1.39e-04
Training:  76%|███████████████▎    | 7640/10000 [46:30<1:13:46,  1.88s/it, loss=0.3471, lr=1.38e-04]Step  7640/10000 | Loss: 0.3336 | LR: 1.38e-04
Training:  76%|███████████████▎    | 7650/10000 [46:48<1:13:34,  1.88s/it, loss=0.3458, lr=1.38e-04]Step  7650/10000 | Loss: 0.3369 | LR: 1.38e-04
Training:  77%|███████████████▎    | 7660/10000 [47:07<1:13:56,  1.90s/it, loss=0.3560, lr=1.37e-04]Step  7660/10000 | Loss: 0.3376 | LR: 1.37e-04
Training:  77%|███████████████▎    | 7668/10000 [47:22<1:12:57,  1.88s/it, loss=0.3161, lr=1.36e-04]
================================================================================
Completed Epoch 92 - Restarting dataset from beginning
================================================================================

Training:  77%|███████████████▎    | 7670/10000 [47:26<1:12:48,  1.88s/it, loss=0.3132, lr=1.36e-04]Step  7670/10000 | Loss: 0.3340 | LR: 1.36e-04
Training:  77%|███████████████▎    | 7680/10000 [47:45<1:12:35,  1.88s/it, loss=0.3173, lr=1.36e-04]Step  7680/10000 | Loss: 0.3431 | LR: 1.36e-04
Training:  77%|███████████████▍    | 7690/10000 [48:04<1:12:16,  1.88s/it, loss=0.3225, lr=1.35e-04]Step  7690/10000 | Loss: 0.3370 | LR: 1.35e-04
Training:  77%|███████████████▍    | 7700/10000 [48:22<1:11:55,  1.88s/it, loss=0.3352, lr=1.34e-04]Step  7700/10000 | Loss: 0.3352 | LR: 1.34e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_7700.pt
🗑️  Removed old checkpoint: checkpoint_step_7200.pt
Training:  77%|███████████████▍    | 7710/10000 [48:58<1:19:56,  2.09s/it, loss=0.3485, lr=1.34e-04]Step  7710/10000 | Loss: 0.3352 | LR: 1.34e-04
Training:  77%|███████████████▍    | 7720/10000 [49:17<1:11:37,  1.88s/it, loss=0.3192, lr=1.33e-04]Step  7720/10000 | Loss: 0.3385 | LR: 1.33e-04
Training:  77%|███████████████▍    | 7730/10000 [49:36<1:11:07,  1.88s/it, loss=0.3388, lr=1.33e-04]Step  7730/10000 | Loss: 0.3332 | LR: 1.33e-04
Training:  77%|███████████████▍    | 7740/10000 [49:55<1:10:43,  1.88s/it, loss=0.3196, lr=1.32e-04]Step  7740/10000 | Loss: 0.3390 | LR: 1.32e-04
Training:  78%|███████████████▌    | 7750/10000 [50:14<1:10:29,  1.88s/it, loss=0.3219, lr=1.31e-04]Step  7750/10000 | Loss: 0.3382 | LR: 1.31e-04
Training:  78%|███████████████▌    | 7751/10000 [50:15<1:10:20,  1.88s/it, loss=0.3139, lr=1.31e-04]
================================================================================
Completed Epoch 93 - Restarting dataset from beginning
================================================================================

Training:  78%|███████████████▌    | 7760/10000 [50:32<1:10:19,  1.88s/it, loss=0.3258, lr=1.31e-04]Step  7760/10000 | Loss: 0.3366 | LR: 1.31e-04
Training:  78%|███████████████▌    | 7770/10000 [50:51<1:10:06,  1.89s/it, loss=0.3406, lr=1.30e-04]Step  7770/10000 | Loss: 0.3392 | LR: 1.30e-04
Training:  78%|███████████████▌    | 7780/10000 [51:10<1:09:35,  1.88s/it, loss=0.3558, lr=1.30e-04]Step  7780/10000 | Loss: 0.3334 | LR: 1.30e-04
Training:  78%|███████████████▌    | 7790/10000 [51:29<1:09:10,  1.88s/it, loss=0.3177, lr=1.29e-04]Step  7790/10000 | Loss: 0.3365 | LR: 1.29e-04
Training:  78%|███████████████▌    | 7800/10000 [51:48<1:08:53,  1.88s/it, loss=0.3178, lr=1.28e-04]Step  7800/10000 | Loss: 0.3356 | LR: 1.28e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_7800.pt
🗑️  Removed old checkpoint: checkpoint_step_7300.pt
Training:  78%|███████████████▌    | 7810/10000 [52:24<1:16:22,  2.09s/it, loss=0.3588, lr=1.28e-04]Step  7810/10000 | Loss: 0.3335 | LR: 1.28e-04
Training:  78%|███████████████▋    | 7820/10000 [52:43<1:08:26,  1.88s/it, loss=0.3750, lr=1.27e-04]Step  7820/10000 | Loss: 0.3375 | LR: 1.27e-04
Training:  78%|███████████████▋    | 7830/10000 [53:01<1:07:43,  1.87s/it, loss=0.3313, lr=1.27e-04]Step  7830/10000 | Loss: 0.3352 | LR: 1.27e-04
Training:  78%|███████████████▋    | 7834/10000 [53:09<1:07:44,  1.88s/it, loss=0.3255, lr=1.26e-04]
================================================================================
Completed Epoch 94 - Restarting dataset from beginning
================================================================================

Training:  78%|███████████████▋    | 7840/10000 [53:20<1:07:36,  1.88s/it, loss=0.3997, lr=1.26e-04]Step  7840/10000 | Loss: 0.3396 | LR: 1.26e-04
Training:  78%|███████████████▋    | 7850/10000 [53:39<1:07:28,  1.88s/it, loss=0.3370, lr=1.25e-04]Step  7850/10000 | Loss: 0.3420 | LR: 1.25e-04
Training:  79%|███████████████▋    | 7860/10000 [53:58<1:07:26,  1.89s/it, loss=0.3085, lr=1.25e-04]Step  7860/10000 | Loss: 0.3335 | LR: 1.25e-04
Training:  79%|███████████████▋    | 7870/10000 [54:17<1:06:13,  1.87s/it, loss=0.3328, lr=1.24e-04]Step  7870/10000 | Loss: 0.3341 | LR: 1.24e-04
Training:  79%|███████████████▊    | 7880/10000 [54:35<1:05:57,  1.87s/it, loss=0.3202, lr=1.24e-04]Step  7880/10000 | Loss: 0.3351 | LR: 1.24e-04
Training:  79%|███████████████▊    | 7890/10000 [54:54<1:06:28,  1.89s/it, loss=0.3127, lr=1.23e-04]Step  7890/10000 | Loss: 0.3317 | LR: 1.23e-04
Training:  79%|███████████████▊    | 7900/10000 [55:13<1:06:49,  1.91s/it, loss=0.3374, lr=1.23e-04]Step  7900/10000 | Loss: 0.3351 | LR: 1.23e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_7900.pt
🗑️  Removed old checkpoint: checkpoint_step_7400.pt
Training:  79%|███████████████▊    | 7910/10000 [55:49<1:12:27,  2.08s/it, loss=0.3289, lr=1.22e-04]Step  7910/10000 | Loss: 0.3366 | LR: 1.22e-04
Training:  79%|███████████████▊    | 7918/10000 [56:04<1:05:22,  1.88s/it, loss=0.3263, lr=1.22e-04]
================================================================================
Completed Epoch 95 - Restarting dataset from beginning
================================================================================

Training:  79%|███████████████▊    | 7920/10000 [56:08<1:04:59,  1.87s/it, loss=0.3163, lr=1.21e-04]Step  7920/10000 | Loss: 0.3315 | LR: 1.21e-04
Training:  79%|███████████████▊    | 7930/10000 [56:26<1:04:27,  1.87s/it, loss=0.3293, lr=1.21e-04]Step  7930/10000 | Loss: 0.3506 | LR: 1.21e-04
Training:  79%|███████████████▉    | 7940/10000 [56:45<1:04:28,  1.88s/it, loss=0.3265, lr=1.20e-04]Step  7940/10000 | Loss: 0.3342 | LR: 1.20e-04
Training:  80%|███████████████▉    | 7950/10000 [57:04<1:03:53,  1.87s/it, loss=0.3220, lr=1.20e-04]Step  7950/10000 | Loss: 0.3346 | LR: 1.20e-04
Training:  80%|███████████████▉    | 7960/10000 [57:22<1:03:26,  1.87s/it, loss=0.3203, lr=1.19e-04]Step  7960/10000 | Loss: 0.3340 | LR: 1.19e-04
Training:  80%|███████████████▉    | 7970/10000 [57:41<1:03:11,  1.87s/it, loss=0.3411, lr=1.19e-04]Step  7970/10000 | Loss: 0.3323 | LR: 1.19e-04
Training:  80%|███████████████▉    | 7980/10000 [58:00<1:02:51,  1.87s/it, loss=0.3235, lr=1.18e-04]Step  7980/10000 | Loss: 0.3301 | LR: 1.18e-04
Training:  80%|███████████████▉    | 7990/10000 [58:19<1:02:47,  1.87s/it, loss=0.3219, lr=1.17e-04]Step  7990/10000 | Loss: 0.3375 | LR: 1.17e-04
Training:  80%|████████████████    | 8000/10000 [58:37<1:02:25,  1.87s/it, loss=0.3184, lr=1.17e-04]Step  8000/10000 | Loss: 0.3346 | LR: 1.17e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_8000.pt
🗑️  Removed old checkpoint: checkpoint_step_7500.pt

--------------------------------------------------------------------------------
Sample Generation at Step 8000:
--------------------------------------------------------------------------------

Prompt: 'The future of artificial intelligence'
Output: The future of artificial intelligence of Tiber.!That faithfullyeer decline thee,
 thou's me: thoust me that my, may not me,And he brought to sometime
 you tears blast house for wars,And slip ground
 thank all likereams;'s,

Prompt: 'Once upon a time'
Output: Once upon a time
 seemed now'll aolly away Pro by Richard of;Not
ne it Romeo Romeo Romeo be anduscius,Astw prideToOf too.
Melf may counsel counsel counsel so of,My pres pres pres
ath overretched,

Prompt: 'In the beginning'
Output: In the beginningts.
N, our, our,:'llw the, may youCons!
MRARD
H: must, escalation no.
Firstician
icode
ie you!man passion her to!all Bca
rob hated

Prompt: 'The quick brown fox'
Output: The quick brown fox Oxford val Clifford him
 of cries III
stUTYC:
 Rogers as as brow brow brow brow brow brow brow brow,odic my,No
 both more me thatingu cre in,But, this he die.
H, he gone

--------------------------------------------------------------------------------

Training:  80%|████████████████    | 8001/10000 [59:09<6:04:06, 10.93s/it, loss=0.3267, lr=1.17e-04]
================================================================================
Completed Epoch 96 - Restarting dataset from beginning
================================================================================

Training:  80%|████████████████    | 8010/10000 [59:26<1:14:00,  2.23s/it, loss=0.3373, lr=1.16e-04]Step  8010/10000 | Loss: 0.3395 | LR: 1.16e-04
Training:  80%|████████████████    | 8020/10000 [59:45<1:01:50,  1.87s/it, loss=0.3165, lr=1.16e-04]Step  8020/10000 | Loss: 0.3370 | LR: 1.16e-04
Training:  80%|██████████████▍   | 8030/10000 [1:00:04<1:01:12,  1.86s/it, loss=0.3213, lr=1.15e-04]Step  8030/10000 | Loss: 0.3322 | LR: 1.15e-04
Training:  80%|██████████████▍   | 8040/10000 [1:00:22<1:00:51,  1.86s/it, loss=0.3185, lr=1.15e-04]Step  8040/10000 | Loss: 0.3339 | LR: 1.15e-04
Training:  80%|██████████████▍   | 8050/10000 [1:00:41<1:00:35,  1.86s/it, loss=0.3379, lr=1.14e-04]Step  8050/10000 | Loss: 0.3372 | LR: 1.14e-04
Training:  81%|██████████████▌   | 8060/10000 [1:01:00<1:00:14,  1.86s/it, loss=0.3050, lr=1.14e-04]Step  8060/10000 | Loss: 0.3318 | LR: 1.14e-04
Training:  81%|████████████████▏   | 8070/10000 [1:01:18<59:57,  1.86s/it, loss=0.3522, lr=1.13e-04]Step  8070/10000 | Loss: 0.3371 | LR: 1.13e-04
Training:  81%|██████████████▌   | 8080/10000 [1:01:37<1:00:40,  1.90s/it, loss=0.3872, lr=1.13e-04]Step  8080/10000 | Loss: 0.3362 | LR: 1.13e-04
Training:  81%|████████████████▏   | 8084/10000 [1:01:44<59:46,  1.87s/it, loss=0.3120, lr=1.12e-04]
================================================================================
Completed Epoch 97 - Restarting dataset from beginning
================================================================================

Training:  81%|████████████████▏   | 8090/10000 [1:01:56<59:22,  1.86s/it, loss=0.3317, lr=1.12e-04]Step  8090/10000 | Loss: 0.3343 | LR: 1.12e-04
Training:  81%|████████████████▏   | 8100/10000 [1:02:14<59:01,  1.86s/it, loss=0.3618, lr=1.12e-04]Step  8100/10000 | Loss: 0.3382 | LR: 1.12e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_8100.pt
🗑️  Removed old checkpoint: checkpoint_step_7600.pt
Training:  81%|██████████████▌   | 8110/10000 [1:02:50<1:05:19,  2.07s/it, loss=0.3487, lr=1.11e-04]Step  8110/10000 | Loss: 0.3333 | LR: 1.11e-04
Training:  81%|████████████████▏   | 8120/10000 [1:03:09<58:36,  1.87s/it, loss=0.3254, lr=1.11e-04]Step  8120/10000 | Loss: 0.3339 | LR: 1.11e-04
Training:  81%|████████████████▎   | 8130/10000 [1:03:27<58:17,  1.87s/it, loss=0.3483, lr=1.10e-04]Step  8130/10000 | Loss: 0.3354 | LR: 1.10e-04
Training:  81%|████████████████▎   | 8140/10000 [1:03:46<57:49,  1.87s/it, loss=0.3362, lr=1.09e-04]Step  8140/10000 | Loss: 0.3302 | LR: 1.09e-04
Training:  82%|████████████████▎   | 8150/10000 [1:04:05<57:31,  1.87s/it, loss=0.3050, lr=1.09e-04]Step  8150/10000 | Loss: 0.3346 | LR: 1.09e-04
Training:  82%|████████████████▎   | 8160/10000 [1:04:23<57:10,  1.86s/it, loss=0.3416, lr=1.08e-04]Step  8160/10000 | Loss: 0.3361 | LR: 1.08e-04
Training:  82%|████████████████▎   | 8167/10000 [1:04:36<57:01,  1.87s/it, loss=0.3265, lr=1.08e-04]
================================================================================
Completed Epoch 98 - Restarting dataset from beginning
================================================================================

Training:  82%|████████████████▎   | 8170/10000 [1:04:42<56:49,  1.86s/it, loss=0.3503, lr=1.08e-04]Step  8170/10000 | Loss: 0.3328 | LR: 1.08e-04
Training:  82%|████████████████▎   | 8180/10000 [1:05:01<56:35,  1.87s/it, loss=0.3669, lr=1.07e-04]Step  8180/10000 | Loss: 0.3388 | LR: 1.07e-04
Training:  82%|████████████████▍   | 8190/10000 [1:05:19<56:13,  1.86s/it, loss=0.3416, lr=1.07e-04]Step  8190/10000 | Loss: 0.3331 | LR: 1.07e-04
Training:  82%|████████████████▍   | 8200/10000 [1:05:38<55:59,  1.87s/it, loss=0.3409, lr=1.06e-04]Step  8200/10000 | Loss: 0.3350 | LR: 1.06e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_8200.pt
🗑️  Removed old checkpoint: checkpoint_step_7700.pt
Training:  82%|██████████████▊   | 8210/10000 [1:06:14<1:02:06,  2.08s/it, loss=0.3287, lr=1.06e-04]Step  8210/10000 | Loss: 0.3349 | LR: 1.06e-04
Training:  82%|████████████████▍   | 8220/10000 [1:06:33<55:55,  1.88s/it, loss=0.3443, lr=1.05e-04]Step  8220/10000 | Loss: 0.3319 | LR: 1.05e-04
Training:  82%|████████████████▍   | 8230/10000 [1:06:52<54:56,  1.86s/it, loss=0.3595, lr=1.05e-04]Step  8230/10000 | Loss: 0.3308 | LR: 1.05e-04
Training:  82%|████████████████▍   | 8240/10000 [1:07:10<55:09,  1.88s/it, loss=0.3312, lr=1.04e-04]Step  8240/10000 | Loss: 0.3358 | LR: 1.04e-04
Training:  82%|████████████████▌   | 8250/10000 [1:07:29<54:23,  1.87s/it, loss=0.3206, lr=1.04e-04]Step  8250/10000 | Loss: 0.3340 | LR: 1.04e-04
Training:  83%|████████████████▌   | 8251/10000 [1:07:31<54:20,  1.86s/it, loss=0.3269, lr=1.04e-04]
================================================================================
Completed Epoch 99 - Restarting dataset from beginning
================================================================================

Training:  83%|████████████████▌   | 8260/10000 [1:07:48<54:06,  1.87s/it, loss=0.3549, lr=1.03e-04]Step  8260/10000 | Loss: 0.3359 | LR: 1.03e-04
Training:  83%|████████████████▌   | 8270/10000 [1:08:07<53:57,  1.87s/it, loss=0.3236, lr=1.03e-04]Step  8270/10000 | Loss: 0.3349 | LR: 1.03e-04
Training:  83%|████████████████▌   | 8280/10000 [1:08:25<53:28,  1.87s/it, loss=0.3310, lr=1.03e-04]Step  8280/10000 | Loss: 0.3325 | LR: 1.03e-04
Training:  83%|████████████████▌   | 8290/10000 [1:08:44<54:26,  1.91s/it, loss=0.3685, lr=1.02e-04]Step  8290/10000 | Loss: 0.3339 | LR: 1.02e-04
Training:  83%|████████████████▌   | 8300/10000 [1:09:03<53:53,  1.90s/it, loss=0.3134, lr=1.02e-04]Step  8300/10000 | Loss: 0.3329 | LR: 1.02e-04

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_8300.pt
🗑️  Removed old checkpoint: checkpoint_step_7800.pt
Training:  83%|████████████████▌   | 8310/10000 [1:09:39<59:54,  2.13s/it, loss=0.3416, lr=1.01e-04]Step  8310/10000 | Loss: 0.3311 | LR: 1.01e-04
Training:  83%|████████████████▋   | 8320/10000 [1:09:58<52:32,  1.88s/it, loss=0.3313, lr=1.01e-04]Step  8320/10000 | Loss: 0.3363 | LR: 1.01e-04
Training:  83%|████████████████▋   | 8330/10000 [1:10:17<53:00,  1.90s/it, loss=0.3509, lr=1.00e-04]Step  8330/10000 | Loss: 0.3342 | LR: 1.00e-04
Training:  83%|████████████████▋   | 8334/10000 [1:10:25<52:49,  1.90s/it, loss=0.3135, lr=1.00e-04]
================================================================================
Completed Epoch 100 - Restarting dataset from beginning
================================================================================

Training:  83%|████████████████▋   | 8340/10000 [1:10:36<52:41,  1.90s/it, loss=0.3225, lr=9.97e-05]Step  8340/10000 | Loss: 0.3347 | LR: 9.97e-05
Training:  84%|████████████████▋   | 8350/10000 [1:10:55<52:22,  1.90s/it, loss=0.3568, lr=9.92e-05]Step  8350/10000 | Loss: 0.3364 | LR: 9.92e-05
Training:  84%|████████████████▋   | 8360/10000 [1:11:15<52:39,  1.93s/it, loss=0.3224, lr=9.87e-05]Step  8360/10000 | Loss: 0.3327 | LR: 9.87e-05
Training:  84%|████████████████▋   | 8370/10000 [1:11:33<50:53,  1.87s/it, loss=0.3475, lr=9.83e-05]Step  8370/10000 | Loss: 0.3324 | LR: 9.83e-05
Training:  84%|████████████████▊   | 8380/10000 [1:11:52<51:36,  1.91s/it, loss=0.3142, lr=9.78e-05]Step  8380/10000 | Loss: 0.3346 | LR: 9.78e-05
Training:  84%|████████████████▊   | 8390/10000 [1:12:11<50:23,  1.88s/it, loss=0.3915, lr=9.74e-05]Step  8390/10000 | Loss: 0.3322 | LR: 9.74e-05
Training:  84%|████████████████▊   | 8400/10000 [1:12:30<50:06,  1.88s/it, loss=0.3262, lr=9.69e-05]Step  8400/10000 | Loss: 0.3328 | LR: 9.69e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_8400.pt
🗑️  Removed old checkpoint: checkpoint_step_7900.pt
Training:  84%|████████████████▊   | 8410/10000 [1:13:06<55:28,  2.09s/it, loss=0.3303, lr=9.65e-05]Step  8410/10000 | Loss: 0.3352 | LR: 9.65e-05
Training:  84%|████████████████▊   | 8417/10000 [1:13:19<49:55,  1.89s/it, loss=0.3116, lr=9.62e-05]
================================================================================
Completed Epoch 101 - Restarting dataset from beginning
================================================================================

Training:  84%|████████████████▊   | 8420/10000 [1:13:25<49:31,  1.88s/it, loss=0.3416, lr=9.60e-05]Step  8420/10000 | Loss: 0.3314 | LR: 9.60e-05
Training:  84%|████████████████▊   | 8430/10000 [1:13:43<49:04,  1.88s/it, loss=0.3191, lr=9.56e-05]Step  8430/10000 | Loss: 0.3365 | LR: 9.56e-05
Training:  84%|████████████████▉   | 8440/10000 [1:14:02<48:46,  1.88s/it, loss=0.3828, lr=9.51e-05]Step  8440/10000 | Loss: 0.3330 | LR: 9.51e-05
Training:  84%|████████████████▉   | 8450/10000 [1:14:21<49:15,  1.91s/it, loss=0.3400, lr=9.47e-05]Step  8450/10000 | Loss: 0.3324 | LR: 9.47e-05
Training:  85%|████████████████▉   | 8460/10000 [1:14:40<48:11,  1.88s/it, loss=0.3469, lr=9.43e-05]Step  8460/10000 | Loss: 0.3330 | LR: 9.43e-05
Training:  85%|████████████████▉   | 8470/10000 [1:14:59<47:47,  1.87s/it, loss=0.3300, lr=9.38e-05]Step  8470/10000 | Loss: 0.3321 | LR: 9.38e-05
Training:  85%|████████████████▉   | 8480/10000 [1:15:17<47:31,  1.88s/it, loss=0.3480, lr=9.34e-05]Step  8480/10000 | Loss: 0.3310 | LR: 9.34e-05
Training:  85%|████████████████▉   | 8490/10000 [1:15:36<47:17,  1.88s/it, loss=0.3594, lr=9.30e-05]Step  8490/10000 | Loss: 0.3338 | LR: 9.30e-05
Training:  85%|█████████████████   | 8500/10000 [1:15:55<47:41,  1.91s/it, loss=0.3251, lr=9.25e-05]Step  8500/10000 | Loss: 0.3325 | LR: 9.25e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_8500.pt
🗑️  Removed old checkpoint: checkpoint_step_8000.pt

--------------------------------------------------------------------------------
Sample Generation at Step 8500:
--------------------------------------------------------------------------------

Prompt: 'The future of artificial intelligence'
Output: The future of artificial intelligence of F
ath fastingm grant lawful which
ath neer Ag in to sweete
 terror the of the, Juliet which punitive by,Only
 his petition and twenty.
All
 cons crew in gam for candle;, then MOS'd

Prompt: 'Once upon a time'
Output: Once upon a time
ore mega been.
 abdominal it sonin, by and suchiled where
Had been brief and nameess never incur upIn
 wake shall pass pass pass pass pass tender,That
 sigh and with StaAtt thee help get home:Then

Prompt: 'In the beginning'
Output: In the beginning oflele
ives the blow: then in her is to Event I
 freedom my, you poor, what her, you not.
VUMIA:
'is true
 youreedAsure it Thou stewardship me:She,Please

Prompt: 'The quick brown fox'
Output: The quick brown fox putityWhich dream an ago way
 bid guests
Reader thee.
Mar, thou's while such, point
 stood about neck
 secular and his arms myselfONE
 thoust thyorders like.st, my's,UnderH:


--------------------------------------------------------------------------------

================================================================================
Completed Epoch 102 - Restarting dataset from beginning
================================================================================

Training:  85%|█████████████████   | 8510/10000 [1:16:44<56:25,  2.27s/it, loss=0.3413, lr=9.21e-05]Step  8510/10000 | Loss: 0.3338 | LR: 9.21e-05
Training:  85%|█████████████████   | 8520/10000 [1:17:03<46:51,  1.90s/it, loss=0.3230, lr=9.17e-05]Step  8520/10000 | Loss: 0.3330 | LR: 9.17e-05
Training:  85%|█████████████████   | 8530/10000 [1:17:22<46:17,  1.89s/it, loss=0.3285, lr=9.13e-05]Step  8530/10000 | Loss: 0.3309 | LR: 9.13e-05
Training:  85%|█████████████████   | 8540/10000 [1:17:42<47:10,  1.94s/it, loss=0.3641, lr=9.09e-05]Step  8540/10000 | Loss: 0.3323 | LR: 9.09e-05
Training:  86%|█████████████████   | 8550/10000 [1:18:01<46:49,  1.94s/it, loss=0.3412, lr=9.04e-05]Step  8550/10000 | Loss: 0.3311 | LR: 9.04e-05
Training:  86%|█████████████████   | 8560/10000 [1:18:20<46:19,  1.93s/it, loss=0.3316, lr=9.00e-05]Step  8560/10000 | Loss: 0.3341 | LR: 9.00e-05
Training:  86%|█████████████████▏  | 8570/10000 [1:18:39<45:34,  1.91s/it, loss=0.3239, lr=8.96e-05]Step  8570/10000 | Loss: 0.3345 | LR: 8.96e-05
Training:  86%|█████████████████▏  | 8580/10000 [1:18:59<45:16,  1.91s/it, loss=0.3298, lr=8.92e-05]Step  8580/10000 | Loss: 0.3326 | LR: 8.92e-05
Training:  86%|█████████████████▏  | 8584/10000 [1:19:06<45:10,  1.91s/it, loss=0.3266, lr=8.91e-05]
================================================================================
Completed Epoch 103 - Restarting dataset from beginning
================================================================================

Training:  86%|█████████████████▏  | 8590/10000 [1:19:18<44:52,  1.91s/it, loss=0.3483, lr=8.88e-05]Step  8590/10000 | Loss: 0.3320 | LR: 8.88e-05
Training:  86%|█████████████████▏  | 8600/10000 [1:19:37<44:40,  1.91s/it, loss=0.3216, lr=8.84e-05]Step  8600/10000 | Loss: 0.3356 | LR: 8.84e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_8600.pt
🗑️  Removed old checkpoint: checkpoint_step_8100.pt
Training:  86%|█████████████████▏  | 8610/10000 [1:20:13<49:15,  2.13s/it, loss=0.3350, lr=8.80e-05]Step  8610/10000 | Loss: 0.3311 | LR: 8.80e-05
Training:  86%|█████████████████▏  | 8620/10000 [1:20:32<44:03,  1.92s/it, loss=0.3347, lr=8.76e-05]Step  8620/10000 | Loss: 0.3330 | LR: 8.76e-05
Training:  86%|█████████████████▎  | 8630/10000 [1:20:51<43:41,  1.91s/it, loss=0.3203, lr=8.72e-05]Step  8630/10000 | Loss: 0.3319 | LR: 8.72e-05
Training:  86%|█████████████████▎  | 8640/10000 [1:21:11<43:46,  1.93s/it, loss=0.3143, lr=8.68e-05]Step  8640/10000 | Loss: 0.3291 | LR: 8.68e-05
Training:  86%|█████████████████▎  | 8650/10000 [1:21:30<43:09,  1.92s/it, loss=0.3257, lr=8.65e-05]Step  8650/10000 | Loss: 0.3314 | LR: 8.65e-05
Training:  87%|█████████████████▎  | 8660/10000 [1:21:49<42:57,  1.92s/it, loss=0.4631, lr=8.61e-05]Step  8660/10000 | Loss: 0.3433 | LR: 8.61e-05
Training:  87%|█████████████████▎  | 8667/10000 [1:22:02<42:36,  1.92s/it, loss=0.3653, lr=8.58e-05]
================================================================================
Completed Epoch 104 - Restarting dataset from beginning
================================================================================

Training:  87%|█████████████████▎  | 8670/10000 [1:22:08<42:27,  1.92s/it, loss=0.3649, lr=8.57e-05]Step  8670/10000 | Loss: 0.4043 | LR: 8.57e-05
Training:  87%|█████████████████▎  | 8680/10000 [1:22:27<42:21,  1.93s/it, loss=0.3322, lr=8.53e-05]Step  8680/10000 | Loss: 0.3631 | LR: 8.53e-05
Training:  87%|█████████████████▍  | 8690/10000 [1:22:47<42:25,  1.94s/it, loss=0.3520, lr=8.49e-05]Step  8690/10000 | Loss: 0.3321 | LR: 8.49e-05
Training:  87%|█████████████████▍  | 8700/10000 [1:23:06<41:35,  1.92s/it, loss=0.3397, lr=8.46e-05]Step  8700/10000 | Loss: 0.3375 | LR: 8.46e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_8700.pt
🗑️  Removed old checkpoint: checkpoint_step_8200.pt
Training:  87%|█████████████████▍  | 8710/10000 [1:23:42<44:56,  2.09s/it, loss=0.3112, lr=8.42e-05]Step  8710/10000 | Loss: 0.3306 | LR: 8.42e-05
Training:  87%|█████████████████▍  | 8720/10000 [1:24:01<40:24,  1.89s/it, loss=0.3145, lr=8.38e-05]Step  8720/10000 | Loss: 0.3265 | LR: 8.38e-05
Training:  87%|█████████████████▍  | 8730/10000 [1:24:20<40:12,  1.90s/it, loss=0.3225, lr=8.35e-05]Step  8730/10000 | Loss: 0.3272 | LR: 8.35e-05
Training:  87%|█████████████████▍  | 8740/10000 [1:24:39<39:37,  1.89s/it, loss=0.3566, lr=8.31e-05]Step  8740/10000 | Loss: 0.3405 | LR: 8.31e-05
Training:  88%|█████████████████▌  | 8750/10000 [1:24:57<39:06,  1.88s/it, loss=0.4053, lr=8.27e-05]Step  8750/10000 | Loss: 0.3477 | LR: 8.27e-05

================================================================================
Completed Epoch 105 - Restarting dataset from beginning
================================================================================

Training:  88%|█████████████████▌  | 8760/10000 [1:25:16<38:53,  1.88s/it, loss=0.3363, lr=8.24e-05]Step  8760/10000 | Loss: 0.3506 | LR: 8.24e-05
Training:  88%|█████████████████▌  | 8770/10000 [1:25:35<38:34,  1.88s/it, loss=0.3238, lr=8.20e-05]Step  8770/10000 | Loss: 0.3336 | LR: 8.20e-05
Training:  88%|█████████████████▌  | 8780/10000 [1:25:54<38:11,  1.88s/it, loss=0.3455, lr=8.17e-05]Step  8780/10000 | Loss: 0.3285 | LR: 8.17e-05
Training:  88%|█████████████████▌  | 8790/10000 [1:26:13<37:53,  1.88s/it, loss=0.3204, lr=8.13e-05]Step  8790/10000 | Loss: 0.3322 | LR: 8.13e-05
Training:  88%|█████████████████▌  | 8800/10000 [1:26:32<37:32,  1.88s/it, loss=0.3326, lr=8.10e-05]Step  8800/10000 | Loss: 0.3304 | LR: 8.10e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_8800.pt
🗑️  Removed old checkpoint: checkpoint_step_8300.pt
Training:  88%|█████████████████▌  | 8810/10000 [1:27:08<41:17,  2.08s/it, loss=0.3357, lr=8.06e-05]Step  8810/10000 | Loss: 0.3310 | LR: 8.06e-05
Training:  88%|█████████████████▋  | 8820/10000 [1:27:26<36:52,  1.87s/it, loss=0.3422, lr=8.03e-05]Step  8820/10000 | Loss: 0.3336 | LR: 8.03e-05
Training:  88%|█████████████████▋  | 8830/10000 [1:27:45<36:32,  1.87s/it, loss=0.3334, lr=8.00e-05]Step  8830/10000 | Loss: 0.3434 | LR: 8.00e-05
Training:  88%|█████████████████▋  | 8833/10000 [1:27:51<36:20,  1.87s/it, loss=0.3233, lr=7.99e-05]
================================================================================
Completed Epoch 106 - Restarting dataset from beginning
================================================================================

Training:  88%|█████████████████▋  | 8840/10000 [1:28:04<36:04,  1.87s/it, loss=0.3464, lr=7.96e-05]Step  8840/10000 | Loss: 0.3349 | LR: 7.96e-05
Training:  88%|█████████████████▋  | 8850/10000 [1:28:22<35:43,  1.86s/it, loss=0.3109, lr=7.93e-05]Step  8850/10000 | Loss: 0.3340 | LR: 7.93e-05
Training:  89%|█████████████████▋  | 8860/10000 [1:28:41<35:26,  1.87s/it, loss=0.3307, lr=7.90e-05]Step  8860/10000 | Loss: 0.3284 | LR: 7.90e-05
Training:  89%|█████████████████▋  | 8866/10000 [1:28:52<35:13,  1.86s/it, loss=0.3320, lr=7.88e-05]


================================================================================
SmolLM2-135M Training with MLHA + MoE Architecture
Multi-Latent Head Attention + Mixture of Experts
================================================================================

================================================================================
Training Session Started: 2025-12-03 14:44:07
================================================================================


Device Configuration:
  Device: CUDA (Tesla T4) - FP16
  Mixed Precision: True
  Precision Type: torch.float16

Loading tokenizer...
  Found local tokenizer at: ./models/SmolLM2-135M
Tokenizer loaded: GPT2TokenizerFast
Vocabulary size: 49152

Initializing MLHA + MoE model architecture...
  Attention Type: Multi-Latent Head Attention (MLHA)
  Latent Dimension: 48
  Number of Heads: 9
  MoE Enabled: True
  Number of Experts: 4
  Experts per Token: 2
  MoE Aux Loss Coef: 0.01
Model parameters: 365,997,888

⚙️  Training from scratch (random initialization)
✓ Model initialized with random weights
✓ Model moved to: cuda

Loading dataset...
Tokenizing text from input.txt...

================================================================================
Dataset Configuration (Sequential, Non-overlapping)
================================================================================
Source file: input.txt
Total characters: 1,115,394
Total tokens: 340,993
Compression ratio: 3.27 chars/token
Batch size: 4
Block size (sequence length): 128
Tokens per batch: 512
Number of batches: 666
Total tokens used: 340,993 (no overlap, no repetition)
================================================================================



Using fused AdamW optimizer

================================================================================
📂 Loading checkpoint from: checkpoints_scratch/checkpoint_step_8800.pt
================================================================================
✓ Model state loaded
✓ Optimizer state loaded
✓ Resuming from step: 8800
✓ Last loss: 0.33264559507369995
================================================================================

🔄 Resuming training from step 8800

================================================================================
Starting Training
================================================================================
Max steps: 10000
Batch size: 4
Batches per epoch: 666
Gradient accumulation: 8
Effective batch size: 32
Warmup steps: 500
Checkpoint every: 100 steps
Generate text every: 500 steps
================================================================================

================================================================================
Training Configuration: Sequential, Non-overlapping Data
================================================================================
Each token will be processed EXACTLY ONCE per epoch
No overlap between batches - strictly sequential
Dataset will cycle if max_steps exceeds available batches
================================================================================

Training:  88%|███████████████████▎  | 8800/10000 [00:00<00:00, 128159288.89it/s, resumed_from=8800]⏭️  Skipping 70400 batches to resume from step 8800...
✓ Skipped to step 8800, ready to continue training

Training:  88%|██████████████████▌  | 8810/10000 [00:27<00:01, 824.24it/s, loss=0.3532, lr=8.06e-05]Step  8810/10000 | Loss: 0.3262 | LR: 8.06e-05
Training:  88%|███████████████████▍  | 8820/10000 [00:46<00:25, 47.00it/s, loss=0.3251, lr=8.03e-05]Step  8820/10000 | Loss: 0.3331 | LR: 8.03e-05
Training:  88%|███████████████████▍  | 8830/10000 [01:05<09:15,  2.11it/s, loss=0.3338, lr=8.00e-05]Step  8830/10000 | Loss: 0.3428 | LR: 8.00e-05
Training:  88%|███████████████████▍  | 8837/10000 [01:19<29:24,  1.52s/it, loss=0.3122, lr=7.97e-05]
================================================================================
Completed Epoch 106 - Restarting dataset from beginning
================================================================================

Training:  88%|███████████████████▍  | 8840/10000 [01:24<33:44,  1.75s/it, loss=0.3388, lr=7.96e-05]Step  8840/10000 | Loss: 0.3348 | LR: 7.96e-05
Training:  88%|███████████████████▍  | 8850/10000 [01:44<37:12,  1.94s/it, loss=0.3168, lr=7.93e-05]Step  8850/10000 | Loss: 0.3385 | LR: 7.93e-05
Training:  89%|███████████████████▍  | 8860/10000 [02:03<36:41,  1.93s/it, loss=0.3789, lr=7.90e-05]Step  8860/10000 | Loss: 0.3326 | LR: 7.90e-05
Training:  89%|███████████████████▌  | 8870/10000 [02:22<36:28,  1.94s/it, loss=0.3327, lr=7.86e-05]Step  8870/10000 | Loss: 0.3294 | LR: 7.86e-05
Training:  89%|███████████████████▌  | 8880/10000 [02:42<36:02,  1.93s/it, loss=0.3365, lr=7.83e-05]Step  8880/10000 | Loss: 0.3344 | LR: 7.83e-05
Training:  89%|███████████████████▌  | 8890/10000 [03:01<35:43,  1.93s/it, loss=0.3288, lr=7.80e-05]Step  8890/10000 | Loss: 0.3262 | LR: 7.80e-05
Training:  89%|███████████████████▌  | 8900/10000 [03:21<35:56,  1.96s/it, loss=0.3437, lr=7.77e-05]Step  8900/10000 | Loss: 0.3315 | LR: 7.77e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_8900.pt
🗑️  Removed old checkpoint: checkpoint_step_8400.pt
Training:  89%|███████████████████▌  | 8910/10000 [03:57<39:08,  2.15s/it, loss=0.3651, lr=7.74e-05]Step  8910/10000 | Loss: 0.3373 | LR: 7.74e-05
Training:  89%|███████████████████▌  | 8920/10000 [04:17<34:49,  1.93s/it, loss=0.3240, lr=7.70e-05]Step  8920/10000 | Loss: 0.3343 | LR: 7.70e-05

================================================================================
Completed Epoch 107 - Restarting dataset from beginning
================================================================================

Training:  89%|███████████████████▋  | 8930/10000 [04:36<34:22,  1.93s/it, loss=0.3385, lr=7.67e-05]Step  8930/10000 | Loss: 0.3359 | LR: 7.67e-05
Training:  89%|███████████████████▋  | 8940/10000 [04:55<33:58,  1.92s/it, loss=0.3216, lr=7.64e-05]Step  8940/10000 | Loss: 0.3346 | LR: 7.64e-05
Training:  90%|███████████████████▋  | 8950/10000 [05:15<33:43,  1.93s/it, loss=0.3298, lr=7.61e-05]Step  8950/10000 | Loss: 0.3359 | LR: 7.61e-05
Training:  90%|███████████████████▋  | 8960/10000 [05:34<33:18,  1.92s/it, loss=0.3637, lr=7.58e-05]Step  8960/10000 | Loss: 0.3299 | LR: 7.58e-05
Training:  90%|███████████████████▋  | 8970/10000 [05:53<33:05,  1.93s/it, loss=0.3358, lr=7.55e-05]Step  8970/10000 | Loss: 0.3283 | LR: 7.55e-05
Training:  90%|███████████████████▊  | 8980/10000 [06:13<32:33,  1.92s/it, loss=0.3252, lr=7.52e-05]Step  8980/10000 | Loss: 0.3265 | LR: 7.52e-05
Training:  90%|███████████████████▊  | 8990/10000 [06:32<32:53,  1.95s/it, loss=0.3219, lr=7.49e-05]Step  8990/10000 | Loss: 0.3303 | LR: 7.49e-05
Training:  90%|███████████████████▊  | 9000/10000 [06:52<32:50,  1.97s/it, loss=0.3239, lr=7.46e-05]Step  9000/10000 | Loss: 0.3386 | LR: 7.46e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_9000.pt
🗑️  Removed old checkpoint: checkpoint_step_8500.pt

--------------------------------------------------------------------------------
Sample Generation at Step 9000:
--------------------------------------------------------------------------------

Prompt: 'The future of artificial intelligence'
Output: The future of artificial intelligence, even our pudding towards!
N, we By By By athesethese;For
pect of and Shop gift and for
nd fri, mad,! adm f,!,h,>",,.
Gle! lady there been

Prompt: 'Once upon a time'
Output: Once upon a time
 seemed ETinous;row heranation terms
y soinousinous; which aFollowing father.
 hitherET:
, therein may answer have been wis I
 surrounds bigger anpit to man O I complementary complementaryophysical--
Firstman would

Prompt: 'In the beginning'
Output: In the beginning unto.
COI battleys, we men talk of:
 canRain may theTh weopon, thou's----------------------
 heart unto thee once '.
MANIS
O no caiffant stood up our day thee
 state happy

Prompt: 'The quick brown fox'
Output: The quick brown fox tears out can
' ingent;,oooo whenforth when entertainost, thelf
 looked to this: desperate happiness that all;And
 more, hope glory sweet areorphorph
estt thy,rable vow and the well
 thee

--------------------------------------------------------------------------------

Training:  90%|██████████████████  | 9004/10000 [07:30<1:25:48,  5.17s/it, loss=0.3245, lr=7.45e-05]
================================================================================
Completed Epoch 108 - Restarting dataset from beginning
================================================================================

Training:  90%|███████████████████▊  | 9010/10000 [07:42<38:31,  2.33s/it, loss=0.3523, lr=7.43e-05]Step  9010/10000 | Loss: 0.3321 | LR: 7.43e-05
Training:  90%|███████████████████▊  | 9020/10000 [08:02<32:26,  1.99s/it, loss=0.3210, lr=7.41e-05]Step  9020/10000 | Loss: 0.3470 | LR: 7.41e-05
Training:  90%|███████████████████▊  | 9030/10000 [08:22<32:02,  1.98s/it, loss=0.3427, lr=7.38e-05]Step  9030/10000 | Loss: 0.3313 | LR: 7.38e-05
Training:  90%|███████████████████▉  | 9040/10000 [08:42<31:46,  1.99s/it, loss=0.3337, lr=7.35e-05]Step  9040/10000 | Loss: 0.3319 | LR: 7.35e-05
Training:  90%|███████████████████▉  | 9050/10000 [09:01<31:12,  1.97s/it, loss=0.3196, lr=7.32e-05]Step  9050/10000 | Loss: 0.3312 | LR: 7.32e-05
Training:  91%|███████████████████▉  | 9060/10000 [09:21<31:02,  1.98s/it, loss=0.3125, lr=7.29e-05]Step  9060/10000 | Loss: 0.3262 | LR: 7.29e-05
Training:  91%|███████████████████▉  | 9070/10000 [09:41<31:10,  2.01s/it, loss=0.3249, lr=7.27e-05]Step  9070/10000 | Loss: 0.3301 | LR: 7.27e-05
Training:  91%|███████████████████▉  | 9080/10000 [10:01<30:35,  2.00s/it, loss=0.3352, lr=7.24e-05]Step  9080/10000 | Loss: 0.3421 | LR: 7.24e-05
Training:  91%|███████████████████▉  | 9087/10000 [10:15<30:34,  2.01s/it, loss=0.3131, lr=7.22e-05]
================================================================================
Completed Epoch 109 - Restarting dataset from beginning
================================================================================

Training:  91%|███████████████████▉  | 9090/10000 [10:21<30:22,  2.00s/it, loss=0.3232, lr=7.21e-05]Step  9090/10000 | Loss: 0.3299 | LR: 7.21e-05
Training:  91%|████████████████████  | 9100/10000 [10:41<29:50,  1.99s/it, loss=0.3327, lr=7.19e-05]Step  9100/10000 | Loss: 0.3470 | LR: 7.19e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_9100.pt
🗑️  Removed old checkpoint: checkpoint_step_8600.pt
Training:  91%|████████████████████  | 9110/10000 [11:19<32:54,  2.22s/it, loss=0.3557, lr=7.16e-05]Step  9110/10000 | Loss: 0.3470 | LR: 7.16e-05
Training:  91%|████████████████████  | 9120/10000 [11:39<29:21,  2.00s/it, loss=0.3958, lr=7.14e-05]Step  9120/10000 | Loss: 0.3918 | LR: 7.14e-05
Training:  91%|████████████████████  | 9130/10000 [11:59<29:21,  2.02s/it, loss=0.8615, lr=7.11e-05]Step  9130/10000 | Loss: 0.5830 | LR: 7.11e-05
Training:  91%|████████████████████  | 9140/10000 [12:19<28:39,  2.00s/it, loss=0.8971, lr=7.08e-05]Step  9140/10000 | Loss: 0.8313 | LR: 7.08e-05
Training:  92%|████████████████████▏ | 9150/10000 [12:39<28:11,  1.99s/it, loss=1.5459, lr=7.06e-05]Step  9150/10000 | Loss: 1.1387 | LR: 7.06e-05
Training:  92%|████████████████████▏ | 9160/10000 [12:58<27:13,  1.94s/it, loss=2.1743, lr=7.04e-05]Step  9160/10000 | Loss: 2.0449 | LR: 7.04e-05
Training:  92%|████████████████████▏ | 9170/10000 [13:18<26:47,  1.94s/it, loss=2.3549, lr=7.01e-05]Step  9170/10000 | Loss: 1.9159 | LR: 7.01e-05

================================================================================
Completed Epoch 110 - Restarting dataset from beginning
================================================================================

Training:  92%|████████████████████▏ | 9180/10000 [13:37<26:26,  1.93s/it, loss=1.6287, lr=6.99e-05]Step  9180/10000 | Loss: 1.5640 | LR: 6.99e-05
Training:  92%|████████████████████▏ | 9190/10000 [13:56<26:11,  1.94s/it, loss=0.2987, lr=6.96e-05]Step  9190/10000 | Loss: 0.9678 | LR: 6.96e-05
Training:  92%|████████████████████▏ | 9200/10000 [14:16<25:53,  1.94s/it, loss=0.1252, lr=6.94e-05]Step  9200/10000 | Loss: 0.5361 | LR: 6.94e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_9200.pt
🗑️  Removed old checkpoint: checkpoint_step_8700.pt
Training:  92%|████████████████████▎ | 9210/10000 [14:53<28:23,  2.16s/it, loss=0.3404, lr=6.92e-05]Step  9210/10000 | Loss: 0.3320 | LR: 6.92e-05
Training:  92%|████████████████████▎ | 9220/10000 [15:12<25:21,  1.95s/it, loss=0.2626, lr=6.89e-05]Step  9220/10000 | Loss: 0.3871 | LR: 6.89e-05
Training:  92%|████████████████████▎ | 9230/10000 [15:31<24:35,  1.92s/it, loss=0.2911, lr=6.87e-05]Step  9230/10000 | Loss: 0.3983 | LR: 6.87e-05
Training:  92%|████████████████████▎ | 9240/10000 [15:50<24:06,  1.90s/it, loss=0.5899, lr=6.85e-05]Step  9240/10000 | Loss: 0.4534 | LR: 6.85e-05
Training:  92%|████████████████████▎ | 9250/10000 [16:09<23:53,  1.91s/it, loss=0.2820, lr=6.83e-05]Step  9250/10000 | Loss: 0.3486 | LR: 6.83e-05
Training:  93%|████████████████████▎ | 9253/10000 [16:15<23:40,  1.90s/it, loss=0.1600, lr=6.82e-05]
================================================================================
Completed Epoch 111 - Restarting dataset from beginning
================================================================================

Training:  93%|████████████████████▎ | 9260/10000 [16:28<23:42,  1.92s/it, loss=0.1513, lr=6.80e-05]Step  9260/10000 | Loss: 0.2469 | LR: 6.80e-05
Training:  93%|████████████████████▍ | 9270/10000 [16:48<23:23,  1.92s/it, loss=0.0687, lr=6.78e-05]Step  9270/10000 | Loss: 0.1350 | LR: 6.78e-05
Training:  93%|████████████████████▍ | 9280/10000 [17:07<23:09,  1.93s/it, loss=0.0307, lr=6.76e-05]Step  9280/10000 | Loss: 0.1123 | LR: 6.76e-05
Training:  93%|████████████████████▍ | 9290/10000 [17:27<23:38,  2.00s/it, loss=0.2688, lr=6.74e-05]Step  9290/10000 | Loss: 0.1099 | LR: 6.74e-05
Training:  93%|████████████████████▍ | 9300/10000 [17:46<22:55,  1.96s/it, loss=0.1152, lr=6.72e-05]Step  9300/10000 | Loss: 0.1369 | LR: 6.72e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_9300.pt
🗑️  Removed old checkpoint: checkpoint_step_8800.pt
Training:  93%|████████████████████▍ | 9310/10000 [18:24<25:17,  2.20s/it, loss=0.1174, lr=6.70e-05]Step  9310/10000 | Loss: 0.1196 | LR: 6.70e-05
Training:  93%|████████████████████▌ | 9320/10000 [18:43<22:07,  1.95s/it, loss=0.0459, lr=6.68e-05]Step  9320/10000 | Loss: 0.1345 | LR: 6.68e-05
Training:  93%|████████████████████▌ | 9330/10000 [19:03<22:01,  1.97s/it, loss=0.1664, lr=6.66e-05]Step  9330/10000 | Loss: 0.1638 | LR: 6.66e-05
Training:  93%|████████████████████▌ | 9337/10000 [19:16<21:33,  1.95s/it, loss=0.3047, lr=6.65e-05]
================================================================================
Completed Epoch 112 - Restarting dataset from beginning
================================================================================

Training:  93%|████████████████████▌ | 9340/10000 [19:22<21:33,  1.96s/it, loss=0.1883, lr=6.64e-05]Step  9340/10000 | Loss: 0.1207 | LR: 6.64e-05
Training:  94%|████████████████████▌ | 9350/10000 [19:42<21:12,  1.96s/it, loss=0.0456, lr=6.62e-05]Step  9350/10000 | Loss: 0.0913 | LR: 6.62e-05
Training:  94%|████████████████████▌ | 9360/10000 [20:01<20:41,  1.94s/it, loss=0.0714, lr=6.60e-05]Step  9360/10000 | Loss: 0.0729 | LR: 6.60e-05
Training:  94%|████████████████████▌ | 9370/10000 [20:20<20:11,  1.92s/it, loss=0.0377, lr=6.58e-05]Step  9370/10000 | Loss: 0.0639 | LR: 6.58e-05
Training:  94%|████████████████████▋ | 9380/10000 [20:40<19:45,  1.91s/it, loss=0.1441, lr=6.57e-05]Step  9380/10000 | Loss: 0.0638 | LR: 6.57e-05
Training:  94%|████████████████████▋ | 9390/10000 [20:59<19:33,  1.92s/it, loss=0.0546, lr=6.55e-05]Step  9390/10000 | Loss: 0.0576 | LR: 6.55e-05
Training:  94%|████████████████████▋ | 9400/10000 [21:18<19:06,  1.91s/it, loss=0.0194, lr=6.53e-05]Step  9400/10000 | Loss: 0.0622 | LR: 6.53e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_9400.pt
🗑️  Removed old checkpoint: checkpoint_step_8900.pt
Training:  94%|████████████████████▋ | 9410/10000 [21:54<20:57,  2.13s/it, loss=0.1000, lr=6.51e-05]Step  9410/10000 | Loss: 0.0769 | LR: 6.51e-05
Training:  94%|████████████████████▋ | 9420/10000 [22:14<18:37,  1.93s/it, loss=0.0120, lr=6.50e-05]Step  9420/10000 | Loss: 0.0534 | LR: 6.50e-05

================================================================================
Completed Epoch 113 - Restarting dataset from beginning
================================================================================

Training:  94%|████████████████████▋ | 9430/10000 [22:33<18:00,  1.89s/it, loss=0.0273, lr=6.48e-05]Step  9430/10000 | Loss: 0.0695 | LR: 6.48e-05
Training:  94%|████████████████████▊ | 9440/10000 [22:52<17:43,  1.90s/it, loss=0.0315, lr=6.46e-05]Step  9440/10000 | Loss: 0.0584 | LR: 6.46e-05
Training:  94%|████████████████████▊ | 9450/10000 [23:11<17:21,  1.89s/it, loss=0.0323, lr=6.45e-05]Step  9450/10000 | Loss: 0.0497 | LR: 6.45e-05
Training:  95%|████████████████████▊ | 9460/10000 [23:29<16:39,  1.85s/it, loss=0.0642, lr=6.43e-05]Step  9460/10000 | Loss: 0.0503 | LR: 6.43e-05
Training:  95%|████████████████████▊ | 9470/10000 [23:48<16:15,  1.84s/it, loss=0.0972, lr=6.41e-05]Step  9470/10000 | Loss: 0.0402 | LR: 6.41e-05
Training:  95%|████████████████████▊ | 9480/10000 [24:06<16:00,  1.85s/it, loss=0.0373, lr=6.40e-05]Step  9480/10000 | Loss: 0.0444 | LR: 6.40e-05
Training:  95%|████████████████████▉ | 9490/10000 [24:25<15:38,  1.84s/it, loss=0.0317, lr=6.38e-05]Step  9490/10000 | Loss: 0.0392 | LR: 6.38e-05
Training:  95%|████████████████████▉ | 9500/10000 [24:43<15:23,  1.85s/it, loss=0.0567, lr=6.37e-05]Step  9500/10000 | Loss: 0.0523 | LR: 6.37e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_9500.pt
🗑️  Removed old checkpoint: checkpoint_step_9000.pt

--------------------------------------------------------------------------------
Sample Generation at Step 9500:
--------------------------------------------------------------------------------

Prompt: 'The future of artificial intelligence'
Output: The future of artificial intelligence.Rome, we besch,
 haveNew make Juliet that him to the
 of and lostORAND
: had heart advise pursuit I swollen.
: is l arbit in hum! I Mald: him
 my prayers, that wereRA

Prompt: 'Once upon a time'
Output: Once upon a time
dogsitude friends Margaret a When
 felt horse a- privilege, so he w the
ark the body the duke unjust some and of Dealion
 tre tre at yours upon sovereign
 seems mistress as before long by jealous quit quit quit: Isabel

Prompt: 'In the beginning'
Output: In the beginningJustorth
 thou's camp I on wife this no to.
H, I an:Who this pr run.
 Richard friend my for head
b? peace brothers and I
 your trade follow.
VCUD:I:I

Prompt: 'The quick brown fox'
Output: The quick brown fox tears us reward
 explores nothing toise accusedHave more fill with:
 with ofv- tofu lawst to mother their
ted since did your for hislike which
 father yourself most damable daygo the hour
 state private, thear

--------------------------------------------------------------------------------

Training:  95%|████████████████████▉ | 9503/10000 [25:19<52:43,  6.37s/it, loss=0.0046, lr=6.36e-05]
================================================================================
Completed Epoch 114 - Restarting dataset from beginning
================================================================================

Training:  95%|████████████████████▉ | 9510/10000 [25:32<18:12,  2.23s/it, loss=0.0212, lr=6.35e-05]Step  9510/10000 | Loss: 0.0342 | LR: 6.35e-05
Training:  95%|████████████████████▉ | 9520/10000 [25:51<15:13,  1.90s/it, loss=0.0288, lr=6.34e-05]Step  9520/10000 | Loss: 0.0476 | LR: 6.34e-05
Training:  95%|████████████████████▉ | 9530/10000 [26:10<14:56,  1.91s/it, loss=0.0341, lr=6.33e-05]Step  9530/10000 | Loss: 0.0409 | LR: 6.33e-05
Training:  95%|████████████████████▉ | 9540/10000 [26:29<14:32,  1.90s/it, loss=0.0420, lr=6.31e-05]Step  9540/10000 | Loss: 0.0341 | LR: 6.31e-05
Training:  96%|█████████████████████ | 9550/10000 [26:48<13:51,  1.85s/it, loss=0.0367, lr=6.30e-05]Step  9550/10000 | Loss: 0.0350 | LR: 6.30e-05
Training:  96%|█████████████████████ | 9560/10000 [27:06<13:36,  1.86s/it, loss=0.0678, lr=6.29e-05]Step  9560/10000 | Loss: 0.0298 | LR: 6.29e-05
Training:  96%|█████████████████████ | 9570/10000 [27:25<13:18,  1.86s/it, loss=0.0251, lr=6.27e-05]Step  9570/10000 | Loss: 0.0296 | LR: 6.27e-05
Training:  96%|█████████████████████ | 9580/10000 [27:43<13:02,  1.86s/it, loss=0.0189, lr=6.26e-05]Step  9580/10000 | Loss: 0.0297 | LR: 6.26e-05
Training:  96%|█████████████████████ | 9586/10000 [27:54<12:46,  1.85s/it, loss=0.0202, lr=6.25e-05]
================================================================================
Completed Epoch 115 - Restarting dataset from beginning
================================================================================

Training:  96%|█████████████████████ | 9590/10000 [28:02<12:38,  1.85s/it, loss=0.0209, lr=6.25e-05]Step  9590/10000 | Loss: 0.0245 | LR: 6.25e-05
Training:  96%|█████████████████████ | 9600/10000 [28:20<12:19,  1.85s/it, loss=0.0367, lr=6.24e-05]Step  9600/10000 | Loss: 0.0367 | LR: 6.24e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_9600.pt
🗑️  Removed old checkpoint: checkpoint_step_9100.pt
Training:  96%|█████████████████████▏| 9610/10000 [28:56<13:26,  2.07s/it, loss=0.0129, lr=6.22e-05]Step  9610/10000 | Loss: 0.0281 | LR: 6.22e-05
Training:  96%|█████████████████████▏| 9620/10000 [29:15<11:46,  1.86s/it, loss=0.0344, lr=6.21e-05]Step  9620/10000 | Loss: 0.0374 | LR: 6.21e-05
Training:  96%|█████████████████████▏| 9630/10000 [29:33<11:22,  1.84s/it, loss=0.0357, lr=6.20e-05]Step  9630/10000 | Loss: 0.0384 | LR: 6.20e-05
Training:  96%|█████████████████████▏| 9640/10000 [29:52<11:03,  1.84s/it, loss=0.0355, lr=6.19e-05]Step  9640/10000 | Loss: 0.0305 | LR: 6.19e-05
Training:  96%|█████████████████████▏| 9650/10000 [30:10<10:44,  1.84s/it, loss=0.0301, lr=6.18e-05]Step  9650/10000 | Loss: 0.0266 | LR: 6.18e-05
Training:  97%|█████████████████████▎| 9660/10000 [30:28<10:26,  1.84s/it, loss=0.0220, lr=6.17e-05]Step  9660/10000 | Loss: 0.0298 | LR: 6.17e-05
Training:  97%|█████████████████████▎| 9670/10000 [30:47<10:15,  1.86s/it, loss=0.0190, lr=6.16e-05]Step  9670/10000 | Loss: 0.0247 | LR: 6.16e-05

================================================================================
Completed Epoch 116 - Restarting dataset from beginning
================================================================================

Training:  97%|█████████████████████▎| 9680/10000 [31:06<09:55,  1.86s/it, loss=0.0347, lr=6.15e-05]Step  9680/10000 | Loss: 0.0362 | LR: 6.15e-05
Training:  97%|█████████████████████▎| 9690/10000 [31:24<09:30,  1.84s/it, loss=0.0322, lr=6.14e-05]Step  9690/10000 | Loss: 0.0274 | LR: 6.14e-05
Training:  97%|█████████████████████▎| 9700/10000 [31:43<09:12,  1.84s/it, loss=0.0135, lr=6.13e-05]Step  9700/10000 | Loss: 0.0293 | LR: 6.13e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_9700.pt
🗑️  Removed old checkpoint: checkpoint_step_9200.pt
Training:  97%|█████████████████████▎| 9710/10000 [32:18<09:57,  2.06s/it, loss=0.0129, lr=6.12e-05]Step  9710/10000 | Loss: 0.0309 | LR: 6.12e-05
Training:  97%|█████████████████████▍| 9720/10000 [32:37<08:37,  1.85s/it, loss=0.0237, lr=6.12e-05]Step  9720/10000 | Loss: 0.0302 | LR: 6.12e-05
Training:  97%|█████████████████████▍| 9730/10000 [32:55<08:16,  1.84s/it, loss=0.0352, lr=6.11e-05]Step  9730/10000 | Loss: 0.0255 | LR: 6.11e-05
Training:  97%|█████████████████████▍| 9740/10000 [33:13<07:57,  1.84s/it, loss=0.0172, lr=6.10e-05]Step  9740/10000 | Loss: 0.0314 | LR: 6.10e-05
Training:  98%|█████████████████████▍| 9750/10000 [33:32<07:39,  1.84s/it, loss=0.0211, lr=6.09e-05]Step  9750/10000 | Loss: 0.0298 | LR: 6.09e-05
Training:  98%|█████████████████████▍| 9753/10000 [33:37<07:36,  1.85s/it, loss=0.0090, lr=6.09e-05]
================================================================================
Completed Epoch 117 - Restarting dataset from beginning
================================================================================

Training:  98%|█████████████████████▍| 9760/10000 [33:50<07:22,  1.85s/it, loss=0.0489, lr=6.08e-05]Step  9760/10000 | Loss: 0.0302 | LR: 6.08e-05
Training:  98%|█████████████████████▍| 9770/10000 [34:09<07:06,  1.85s/it, loss=0.0188, lr=6.08e-05]Step  9770/10000 | Loss: 0.0322 | LR: 6.08e-05
Training:  98%|█████████████████████▌| 9780/10000 [34:27<06:44,  1.84s/it, loss=0.0402, lr=6.07e-05]Step  9780/10000 | Loss: 0.0288 | LR: 6.07e-05
Training:  98%|█████████████████████▌| 9790/10000 [34:46<06:25,  1.84s/it, loss=0.0563, lr=6.07e-05]Step  9790/10000 | Loss: 0.0279 | LR: 6.07e-05
Training:  98%|█████████████████████▌| 9800/10000 [35:04<06:09,  1.85s/it, loss=0.0299, lr=6.06e-05]Step  9800/10000 | Loss: 0.0283 | LR: 6.06e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_9800.pt
🗑️  Removed old checkpoint: checkpoint_step_9300.pt
Training:  98%|█████████████████████▌| 9810/10000 [35:39<06:30,  2.05s/it, loss=0.0209, lr=6.05e-05]Step  9810/10000 | Loss: 0.0262 | LR: 6.05e-05
Training:  98%|█████████████████████▌| 9820/10000 [35:58<05:32,  1.85s/it, loss=0.0447, lr=6.05e-05]Step  9820/10000 | Loss: 0.0302 | LR: 6.05e-05
Training:  98%|█████████████████████▋| 9830/10000 [36:16<05:11,  1.83s/it, loss=0.0257, lr=6.04e-05]Step  9830/10000 | Loss: 0.0301 | LR: 6.04e-05
Training:  98%|█████████████████████▋| 9836/10000 [36:27<05:01,  1.84s/it, loss=0.0054, lr=6.04e-05]
================================================================================
Completed Epoch 118 - Restarting dataset from beginning
================================================================================

Training:  98%|█████████████████████▋| 9840/10000 [36:35<04:53,  1.84s/it, loss=0.0281, lr=6.04e-05]Step  9840/10000 | Loss: 0.0263 | LR: 6.04e-05
Training:  98%|█████████████████████▋| 9850/10000 [36:53<04:35,  1.84s/it, loss=0.0245, lr=6.03e-05]Step  9850/10000 | Loss: 0.0334 | LR: 6.03e-05
Training:  99%|█████████████████████▋| 9860/10000 [37:11<04:16,  1.83s/it, loss=0.0627, lr=6.03e-05]Step  9860/10000 | Loss: 0.0291 | LR: 6.03e-05
Training:  99%|█████████████████████▋| 9870/10000 [37:30<03:58,  1.83s/it, loss=0.0184, lr=6.02e-05]Step  9870/10000 | Loss: 0.0294 | LR: 6.02e-05
Training:  99%|█████████████████████▋| 9880/10000 [37:48<03:40,  1.84s/it, loss=0.0162, lr=6.02e-05]Step  9880/10000 | Loss: 0.0299 | LR: 6.02e-05
Training:  99%|█████████████████████▊| 9890/10000 [38:06<03:21,  1.84s/it, loss=0.0249, lr=6.02e-05]Step  9890/10000 | Loss: 0.0262 | LR: 6.02e-05
Training:  99%|█████████████████████▊| 9900/10000 [38:25<03:04,  1.84s/it, loss=0.0379, lr=6.01e-05]Step  9900/10000 | Loss: 0.0273 | LR: 6.01e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_9900.pt
🗑️  Removed old checkpoint: checkpoint_step_9400.pt
Training:  99%|█████████████████████▊| 9910/10000 [39:00<03:04,  2.05s/it, loss=0.0484, lr=6.01e-05]Step  9910/10000 | Loss: 0.0309 | LR: 6.01e-05
Training:  99%|█████████████████████▊| 9919/10000 [39:17<02:29,  1.85s/it, loss=0.0221, lr=6.01e-05]
================================================================================
Completed Epoch 119 - Restarting dataset from beginning
================================================================================

Training:  99%|█████████████████████▊| 9920/10000 [39:19<02:27,  1.84s/it, loss=0.0297, lr=6.01e-05]Step  9920/10000 | Loss: 0.0272 | LR: 6.01e-05
Training:  99%|█████████████████████▊| 9930/10000 [39:37<02:09,  1.84s/it, loss=0.0205, lr=6.01e-05]Step  9930/10000 | Loss: 0.0327 | LR: 6.01e-05
Training:  99%|█████████████████████▊| 9940/10000 [39:56<01:53,  1.89s/it, loss=0.0333, lr=6.01e-05]Step  9940/10000 | Loss: 0.0294 | LR: 6.01e-05
Training: 100%|█████████████████████▉| 9950/10000 [40:14<01:31,  1.83s/it, loss=0.0070, lr=6.00e-05]Step  9950/10000 | Loss: 0.0280 | LR: 6.00e-05
Training: 100%|█████████████████████▉| 9960/10000 [40:33<01:13,  1.83s/it, loss=0.0174, lr=6.00e-05]Step  9960/10000 | Loss: 0.0290 | LR: 6.00e-05
Training: 100%|█████████████████████▉| 9970/10000 [40:51<00:55,  1.85s/it, loss=0.0490, lr=6.00e-05]Step  9970/10000 | Loss: 0.0273 | LR: 6.00e-05
Training: 100%|█████████████████████▉| 9980/10000 [41:10<00:36,  1.85s/it, loss=0.0163, lr=6.00e-05]Step  9980/10000 | Loss: 0.0254 | LR: 6.00e-05
Training: 100%|█████████████████████▉| 9990/10000 [41:28<00:18,  1.85s/it, loss=0.0740, lr=6.00e-05]Step  9990/10000 | Loss: 0.0292 | LR: 6.00e-05
Training: 100%|█████████████████████| 10000/10000 [41:47<00:00,  1.84s/it, loss=0.0198, lr=6.00e-05]Step 10000/10000 | Loss: 0.0273 | LR: 6.00e-05

✓ Checkpoint saved: checkpoints_scratch/checkpoint_step_10000.pt
🗑️  Removed old checkpoint: checkpoint_step_9500.pt

--------------------------------------------------------------------------------
Sample Generation at Step 10000:
--------------------------------------------------------------------------------

Prompt: 'The future of artificial intelligence'
Output: The future of artificial intelligence
 lived illshaped; withkef f hath anchor
 sameaddle't: dishon, ' a-'s, reeds Clarence
 want proper;,,, say sulf Rome posts Rome
 givingcon,
 guest guest If be'd, to us,

Prompt: 'Once upon a time'
Output: Once upon a time
in l.
LY:He moss me you they
, I Used Cop may;ost seem be so, say
 am as easy globe this sacs me'd me
's body a husband
indices free handfast that may Jr no

Prompt: 'In the beginning'
Output: In the beginning I nameod,
 love kill a chin aateer
 all. Angel: if were poor,ther this discourse
,I thee un'd: then art herself
 descent
umperlyine neer MA'dnew,'s wants must all

Prompt: 'The quick brown fox'
Output: The quick brown fox them and:

 foot'd that, Legislature are,Fear
self Lancasterit soldier
 am'd France sending mas's.
 are golden, find kind, muchment Equ
 com thou Lordo lockong placeyam
Even the toad where

--------------------------------------------------------------------------------

Training: 100%|█████████████████████| 10000/10000 [42:17<00:00,  3.94it/s, loss=0.0198, lr=6.00e-05]

✓ Final model saved: checkpoints_scratch/final_model.pt

================================================================================
Training Complete!
================================================================================

================================================================================
GENERATING FINAL OUTPUTS (5 samples)
================================================================================

================================================================================
FINAL MODEL OUTPUTS - Generating 5 Samples
================================================================================

────────────────────────────────────────────────────────────────────────────────
Sample 1/5
────────────────────────────────────────────────────────────────────────────────
Prompt: "The future of artificial intelligence"
────────────────────────────────────────────────────────────────────────────────
The future of artificial intelligence
 prosperous her; ha she not captain tongue tell,' whom will showTh
 now into mercy Vienna tears smiles
PETCH: so as the SimpleES lifeThLetTo,Her istake.
ROO:If did dwell not I her,She not my, it.
PAINA
 tactics and of.
PAINA
 him: she ruled me: I but virtuousclos
app r a that is: grant; so, I, sinTomun
--esch, greet own,:No my love this,Here
 this.Come, is l to power as.Go, deceit by worst dialnull There firing firingves love her as as for
 Der gone conscience girl What and lords' saw;'s

────────────────────────────────────────────────────────────────────────────────
Sample 2/5
────────────────────────────────────────────────────────────────────────────────
Prompt: "Once upon a time in a distant land"
────────────────────────────────────────────────────────────────────────────────
Once upon a time in a distant landThat bodily made anings weeping
 so a he, all trick him the ofINGRO:
 calm thought Harry Harry Harryli and desiresIN
rollingled in;
 not sort with h downrong the
 landscapes never nights:qu.
UTYC:A
 shrouded father moods.
DKEINENT:'s so familiar familiar d he
 noble Py he coming?
She:. I send young sour intertwwith
. connectswell old?
Gle, my father be; every forg off
all exchange queen left there be passingChoose
 carpets, he alreadyygen Rome that honours than;
, thexsxs lost ever so
 l,err Versionor confess, he the of he residing, then isperfect


────────────────────────────────────────────────────────────────────────────────
Sample 3/5
────────────────────────────────────────────────────────────────────────────────
Prompt: "In the year 2050, humanity discovered"
────────────────────────────────────────────────────────────────────────────────
In the year 2050, humanity discovered
H made tedious thiswee: father
 husband bring, thus Hindus Hindus Criticism
 noted here granules horizontal horizontal horizontal horizontal
w green of.
BICA,vous, usur'drate,
 left say work will.
HENS:With
 gast as act forars bases thou it done?
 ================================================================= of mad,No cohe; peopleAll
ose True shall.
CAMLOEST:Ha
oes make vass, we after cousin Ah
 this's; diocese, am for: beauty
 sketch yourself mostly.
Fwell thouerrt not:O I sees,That sink it my, fel fel fel priests not
your
 ferallerionello thouest less to.
's lives kindly
LEESF

────────────────────────────────────────────────────────────────────────────────
Sample 4/5
────────────────────────────────────────────────────────────────────────────────
Prompt: "The most important lesson I learned was"
────────────────────────────────────────────────────────────────────────────────
The most important lesson I learned was brought in,�
 or I more be up cra you more me.
VGUC:: when am Kub
 what recorder suit now lies down do.
LIO
Th Apps ofic past: if not told,tis.
raat it for, moreours for now bid brother.
ANGO:We follows safe
iorens is wildernessoning my: unnecess braveschool, heart.
L for look when was ourmory his;This had
 too frombled our ingenious bell truth truth truth matterThat:ourgeoisF wrink,inking yourness thought
 greet own botany Mode Mode is pitWhere thy heart
 manatic-aking.
 away and force give, Tyt not muchmentTh
 mucosal, more

────────────────────────────────────────────────────────────────────────────────
Sample 5/5
────────────────────────────────────────────────────────────────────────────────
Prompt: "Scientists recently announced a breakthrough in"
────────────────────────────────────────────────────────────────────────────────
Scientists recently announced a breakthrough in,Buti ainker
 were as more be than, nowskip, then quickly settle settle settle settle calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness calmness by'd,
 a flood knowing to myrowsrows.
 keeps,,, to such Heat revenge it,
 smoothly foul foul.
GORY
: double, he die my lie
 you manyign lives out … Who, my cousin
 guess f ' teaches torubs warm can, fetch fetch
 by worth worth pains him.
LY: is,, compound strifeNA
 leave.--ages H,serv mys tears firesaunt inexposed
 feed of witness this: at

================================================================================

✓ Final outputs saved to: checkpoints_scratch/final_outputs.txt

================================================================================
ALL TRAINING COMPLETE!
================================================================================

```