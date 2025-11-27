# First Steps: Training on One GPU

The section provides the foundation for training Large Language Models (LLMs) on a single GPU.

### Basic Training & Batch Size
-  **Single-GPU Training Steps:** Training typically involves a **forward pass** (processing inputs), a **backward pass** (computing gradients), and an **optimization step** (updating parameters).
    ![Training Steps](./images/02/02_train_steps.png)
-  **Batch Size (`bs`) is Crucial:** It affects both model **convergence** and **throughput**.
    -  Small batch sizes introduce **gradient noise**, which can prevent optimal final performance.
    -  Large batch sizes provide accurate gradient estimates but may render convergence slower (as it uses training tokens less optimally).
    -  Small batch sizes increase total training time because optimizer steps are costly.
    - Batch sizes are commonly reported in **tokens** (e.g., 4–60 million tokens per batch) for pretraining, ensuring the metrics are independent of sequence length.
    - In general, the batch size is gradually increased during training to maximize data parallelism and training speed without crossing into the inefficient regime where compute is wasted on redundant gradient information. See [Appendix: Critical Batch Size (CBS) and the Signal-to-Noise Ratio](#appendix-critical-batch-size-cbs-and-the-signal-to-noise-ratio) for more details.

-  **First Scaling Challenge:** Attempting to scale to large batch sizes quickly leads to **out-of-memory (OOM) issues**.

### Memory Usage in Transformers

Training memory consumption is categorized into four main components: 
  - Model weights
  - Model gradients
  - Optimizer states
  - Activations

#### Memory Determinants
-  Memory usage is determined by **tensor shape** (e.g., bs, slen, hid_dim) and **precision** (e.g., FP32 = 4 bytes, BF16 = 2 bytes, FP8 = 1 byte).
-  Non-tensor overhead (e.g., CUDA kernels, fragmentation) typically adds 1–2 GB of usage. However, the overhead is constant and negligible compared to other memory components and is ignored.

#### Memory Profiling Dynamics
![Memory Profiling Dynamics](./images/02/02_memory_profile.png)
-  Memory utilization is **dynamic** and varies widely during a training step.
-  Activations increase during the forward pass; gradients build up during the backward pass as stored activations are cleared.
-  OOM errors sometimes occur after the first step due to the **buildup of the optimizer state**.
- No, the **first step looks different**: the activations increase quickly and then plateau for a while as pytorch allocates memory for the subsequent steps which speeds the later steps (see this [blog](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html))

#### Memory for Weights, Gradients, and Optimizer States
- Calculating the # of parameters in a simple transformer (from [Transformers Math](https://michaelwornow.net/2024/01/18/counting-params-in-transformer)):
$$N = h * v + L * (12 * h^2 + 13 * h) + 2 * h$$ 
    -  The total number of parameters is dominated by the hidden dimension term, which grows quadratically ($h^2$).
    - $L$: number of layers, $h$: hidden dimension, $v$: vocabulary size, $h$ is the hidden dimension.

- Memory requirements for different precision training:

    | Component | FP32 (Full Precision Training) | BF16 (Mixed Precision Training) |
    | :--- | :---: | :---: |
    | **Parameters (weights)** | 4 bytes | 2 bytes (BF16 copy) + 4 bytes (FP32 master copy) = 6 bytes |
    | **Gradients** | 4 bytes | 2 bytes |
    | **Optimizer States (Adam)** | 8 bytes (4 for momentum + 4 for variance) | 8 bytes (4 for momentum + 4 for variance, typically FP32) |
    | **Total per Parameter** | **16 bytes** | **16 bytes** |
  - Note, in mixed precision some frameworks like [nanotron](https://github.com/huggingface/nanotron) also keep a FP32 gradient copy for stability (as bf16 is lossy)
  -  Mixed precision doesn't save overall memory (it can even be more). However:
     - enables faster low-precision operations 
     - **reduces activation memory** during the forward pass.
- Memory requirements for different model sizes:
    | Model Parameters (N) | FP32 or BF16 w/o FP32 Grad Acc | BF16 w/ FP32 Grad Acc |
    | :---: | :---: | :---: |
    | **1B** | 16 GB | 20 GB |
    | **7B** | 112 GB | 140 GB |
    | **70B** | 1120 GB | 1400 GB |
    | **405B** | 6480 GB | 8100 GB |


#### Memory for Activations
- Activations are calculated during the forward pass and are saved as it is required for the backward pass for computing the gradients.
- Calculating the memory for activations:
    $$m_{act} = L \cdot seq \cdot bs \cdot h \cdot \left(34 + \frac{5 \cdot n_{heads} \cdot seq}{h}\right)$$
-  They are the **largest memory burden** for long sequences or large batch sizes.
    ![](images/02/02_act_mem.png)
-  Activation memory scales **linearly with the batch size** and **quadratically with the sequence length**.
- This activation explosion can be mitigated by using activation recomputation (gradient checkpointing)

### Activation Recomputation (Gradient Checkpointing)
-  **Core Idea:** Activations are discarded during the forward pass and **recomputed** during the backward pass, trading memory efficiency for computation time. This technique "tames the activation explosion".
-  **Strategies:**
    -  **Full:** Checkpoints activations between every layer, minimizing memory but increasing compute time by 30–40%.
    -  **Selective:** Discards large but cheap-to-recompute activations (like attention scores) and only checkpoints the expensive ones like feedforward computations. Offers significant memory reduction (e.g., 70%) for minimal compute cost (e.g., 2.7%).
    ![](images/02/02_grad_checkpointing.png)
- FlashAttention natively integrates selective activation recomputation for attention scores. Thus, whenever you use FlashAttention, you are automatically using selective activation recomputation.
- Activation recomputation increases FLOPs but reduces memory access overhead. Since memory access is typically the bottleneck on GPUs, this trade-off often results in faster training despite the extra computation.
-  Recomputation increases the FLOPs but reduces memory access overhead (which is the bottleneck on GPUs), often leading to **faster overall training** on memory-constrained GPUs.
-  There is one more limitation: Activation memory still scales linearly with batch size.

### Gradient Accumulation
-  **Core Idea:** The global batch is split into smaller, manageable **micro-batches**.
-  **Mechanism:** 
    - Forward and backward passes run sequentially on each micro-batch, and gradients are accumulated before a single optimization step is performed.
      - $B_{total}$ = $B_{micro}$ / $N_{acc}$ 
    - Allows the global batch size to be increased arbitrarily while the **activation memory footprint remains constant**.
    - Sequential execution of micro-batches increases compute overhead, slowing down training.

### Pytorch profiler
- It is a tool that allows us to trace and visualize exactly what's happening on both the CPU and the GPU during training and is natively integrated in PyTorch.
- It is essential for visualizing GPU activity, identifying bottlenecks, and tracing kernel execution times.
![Pytorch profiler](./images/02/02_pytorch_profile.png)
- Memory visualization tools:
    - [HF mem. viz](https://huggingface.co/spaces/Leiyre/memory-viz)
    - [Pytorch mem. viz](https://docs.pytorch.org/memory_viz)

## Appendix:

### HFU and MFU
- **Hardware FLOPs Utilization (HFU)**: A measure of training efficiency derived by dividing the actual FLOPS achieved (calculated using "hardware FLOPs," which includes recomputation operations) by the theoretical maximum FLOPS of the GPU/TPU/accelerator.
- **Model FLOPs Utilization (MFU)**: A measure of training efficiency that only takes into account the required operations for the forward and backward passes through the model and does not include recomputation in the measured FLOPs. MFU is often used to compare the training efficiency.

### Critical Batch Size (CBS) and the Signal-to-Noise Ratio
- The **Critical Batch Size (CBS)** is the theoretical threshold in LLM pre-training that marks the limit of compute efficiency. Below this threshold, training operates in a linear scaling regime where doubling the batch size roughly halves the number of training steps required, keeping total compute constant (perfect parallelization). 
- The reasoning behind this limit lies in the Gradient Noise Scale: the ratio of the "true" signal (the correct direction to update weights) to the noise inherent in a random batch of data. 
- Early in training, the error signal is strong and obvious, so even a small batch provides a sufficiently accurate gradient estimate. However, as the model improves, the "signal" becomes subtler and harder to distinguish from noise, requiring exponentially larger batches to average out that noise and provide a stable update direction. 
- Pushing beyond the CBS yields diminishing returns, where the computational cost of processing extra data outweighs the marginal reduction in training steps.

#### Modern Training Strategy: Dynamic Batch Scheduling
- Derived from the fluid nature of the CBS, modern pre-training strategies (used in models like GPT-4 and Llama) employ a Dynamic Batch Size Schedule rather than a fixed value. 
- Since the critical batch size naturally increases as the model's loss decreases, efficient training schedules start with a smaller batch size to navigate the initial, steep loss landscape rapidly and cheaply. 
- As training progresses and the model converges, the batch size is progressively ramped up (often reaching millions of tokens). 
- This approach ensures the training run effectively "rides the curve" of the CBS, maximizing data parallelism and training speed without crossing into the inefficient regime where compute is wasted on redundant gradient information.

> For instance, during DeepSeek-V3/R1 training, the batch size is gradually increased from 3,072 input sequences to 15,360 in the training of the first 469B tokens, then kept at 15,360 input samples for the remaining training.
> Section 4.2 of the [MiniMax-01 technical report](https://filecdn.minimax.chat/_Arxiv_MiniMax_01_Report.pdf) discusses on progressively increasing the batch size during training.
