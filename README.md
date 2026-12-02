### Hi, I'm Jie Gao

AI Infrastructure Engineer at **Kling**, working on **GPU kernels (CUDA / Triton)**, **multimodal & diffusion serving**, and **RL post-training infrastructure**.

### Technical Focus

- **GPU Kernels & Numerical Precision**: Custom CUDA / Triton kernel fusion, bit-exact BF16/FP32 arithmetic across CUDA architectures (SM89 / SM90 / SM100), and numerical stability in low-precision reductions and loss kernels.
- **Multimodal & LLM Serving**: High-throughput inference engines, KV-cache scheduling, and admission / concurrency control ([vLLM-Omni](https://github.com/vllm-project/vllm-omni), [SGLang](https://github.com/sgl-project/sglang)).
- **Multimodal RL Infrastructure**: Diffusion & omni-modality RL post-training pipelines, rollout–training lifecycle, and weight synchronization ([verl-omni](https://github.com/verl-project/verl-omni)).

### Selected Open-Source Contributions

- **[fla-org/flash-linear-attention#1867](https://github.com/fla-org/flash-linear-attention/pull/1867)** — Prevent FP16 gradient underflow and `-inf` NaN in `FusedKLDivLoss` *(Merged)*
- **[fla-org/flash-linear-attention#1863](https://github.com/fla-org/flash-linear-attention/pull/1863)** — Upcast low-precision reductions to FP32 in chunk GKA solve kernels *(Merged)*
- **[verl-project/verl-omni#979](https://github.com/verl-project/verl-omni/pull/979)** — Fix per-sample GRPO-Guard scale and `dt` rescaling in diffusion RL training *(Merged)*

### Contact

- Email: `gj980807378@gmail.com`
