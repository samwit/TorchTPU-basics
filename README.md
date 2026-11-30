# TorchTPU Basics: PyTorch on Google TPUs

These notebooks come from an introductory session on running PyTorch on Google TPUs with [TorchTPU](https://github.com/google-pytorch/torch_tpu). All four run on a hosted Google Colab TPU runtime and need no cloud project, API keys or Drive mounts.

| Notebook | What it shows | Downloads |
|---|---|---|
| [`01_TorchTPU_Basics_colab_demo`](01_TorchTPU_Basics_colab_demo.ipynb) | A tour of TorchTPU's core features, with benchmarks | None |
| [`02_TorchTPU_Colab_Quickstart_basics`](02_TorchTPU_Colab_Quickstart_basics.ipynb) | A short, self-checking "does my setup work?" run | None |
| [`03_TorchTPU_Fashion_Mnist`](03_TorchTPU_Fashion_Mnist.ipynb) | Training a CNN on a real dataset, comparing eager, fuse and compile | Fashion-MNIST (~30 MB) |
| [`04_TorchTPU_HuggingFace_LLM_Colab`](04_TorchTPU_HuggingFace_LLM_Colab.ipynb) | Running a pretrained Hugging Face LLM on the TPU | Qwen3-0.6B weights (~1.5 GB) |

If you're new to TPUs, notebook 02 is the quickest way to confirm everything works. Notebook 01 then covers the concepts in more depth, and 03 and 04 apply them to a real training job and a real model.

## What is TorchTPU?

TorchTPU is the native PyTorch backend for Google TPUs, built by Google together with the PyTorch team at Meta. It replaces PyTorch/XLA, which is now deprecated.

If you've used PyTorch/XLA before, the big change is that TPU tensors are now ordinary PyTorch tensors on a `"tpu"` device, registered through PyTorch's `PrivateUse1` interface. You use it the same way you'd use `"cuda"`:

```python
import torch

device = torch.device("tpu")
x = torch.randn(1024, 1024, device=device)
y = (x @ x).cpu()
```

There's no lazy tensor tracing, no `xm.mark_step()`, and no XLA-specific optimizer calls. Code runs eagerly by default. When you want more speed, you can opt into op fusion or `torch.compile(backend="tpu")`, which still lowers to StableHLO/OpenXLA under the hood.

## The notebooks

### `01_TorchTPU_Basics_colab_demo.ipynb`: a tour of TorchTPU

The main session notebook. It walks through the core features and benchmarks each one on a single TPU v5e chip.

1. **Install and check the hardware.** Confirm a TPU is attached, check the `torch`, `torch_tpu` and `libtpu` versions, and read the chip's properties (HBM, peak bf16 FLOP/s).
2. **Tensors on `"tpu"`.** `.to("tpu")`, `device="tpu"` and `.cpu()`, plus `torch.accelerator.synchronize()` for waiting on the device.
3. **Numerical check and matmul precision.** Compare TPU results against a float64 CPU reference. By default fp32 matmuls run on the bf16 MXU, and `torch.tpu.precision(...)` (or `torch.set_float32_matmul_precision`) lets you trade speed for accuracy.
4. **Matmul throughput.** CPU fp32 versus TPU bf16 at 2048, 4096 and 8192, reported as TFLOP/s and percent of peak.
5. **Eager modes.** The default Strict mode (one op at a time, async with the CPU) versus Defer-and-Fuse, which queues and fuses runs of ops with no code changes. Also covers `TORCH_TPU_LAUNCH_BLOCKING=1` for debugging.
6. **`torch.compile(backend="tpu")`.** Compile an MLP forward pass and compare it with eager, including the first-call compile cost.
7. **Training a small model.** A plain PyTorch training loop with stock `torch.optim.AdamW` on a two-spirals classification task, run both eager and compiled, with a loss curve and decision boundary plot.

Results from the session run (TPU v5e, torch 2.14.1, torch_tpu 0.2.0):

| Test | Time | Notes |
|---|---:|---|
| CPU fp32 matmul 2048 | 31.45 ms | 0.5 TFLOP/s |
| TPU bf16 matmul 2048 | 0.13 ms | 128.7 TFLOP/s (65% of peak) |
| TPU bf16 matmul 4096 | 0.85 ms | 161.8 TFLOP/s (82% of peak) |
| TPU bf16 matmul 8192 | 6.65 ms | 165.5 TFLOP/s (84% of peak) |
| Elementwise chain, strict eager | 24.79 ms | |
| Elementwise chain, defer-and-fuse | 12.82 ms | 1.9x faster once warm |
| MLP forward, eager | 0.36 ms | |
| MLP forward, `torch.compile` | 0.23 ms | 1.6x faster once warm |
| Train step, eager | 2.82 ms | 99.9% accuracy |
| Train step, `torch.compile` | 2.01 ms | 1.4x faster, 99.9% accuracy |

Your numbers will vary with the chip and package versions you get.

### `02_TorchTPU_Colab_Quickstart_basics.ipynb`: a quick sanity check

A shorter, self-checking notebook. Every step asserts its result and prints `PASS`, so it works well as a first "does my setup work?" run, or for anyone who wants the basics without the benchmarks.

1. **Check the software.** Print versions, and install `torch_tpu` only if it's missing.
2. **Connect to the TPU.** Fail early with a clear message if the runtime isn't a TPU, then create a tensor on `tpu:0` and read it back.
3. **Multiply two matrices.** A small exact matmul checked against the known answer.
4. **Train a tiny model.** Fit `y = 3x - 2` with a single `nn.Linear` layer, `loss.backward()` and `optimizer.step()`. Success means the learned weight lands near 3 and the bias near -2.
5. **Compile the trained model.** Run inference through `torch.compile(model, backend="tpu", fullgraph=True, dynamic=False)` and check it matches eager output.

It finishes with a short summary of what TorchTPU changes compared with PyTorch/XLA and a troubleshooting table.

### `03_TorchTPU_Fashion_Mnist.ipynb`: training a CNN on a real dataset

A standard PyTorch CNN training loop on Fashion-MNIST, where the only TPU-specific change is `device = "tpu"`.

1. **Setup.** Install `torch_tpu` if needed and check the chip.
2. **Load Fashion-MNIST.** The raw files are downloaded from the Fashion-MNIST GitHub repo and parsed with NumPy, which avoids installing `torchvision` (that can pull in a mismatched `torch`). The whole dataset (about 200 MB as float32) is moved to the TPU once, so each batch is just an index into it.
3. **Model.** A small CNN (871K parameters) built from standard `torch.nn` layers. It uses `GroupNorm` instead of `BatchNorm`, because with `torch.compile` on torch_tpu 0.2.0, BatchNorm models trained fine but scored only 15–20% at test time. The likely cause is that BatchNorm's running statistics weren't being written back.
4. **Training loop.** A single `train(mode, epochs)` function runs in three modes: `"eager"`, `"fuse"` (Defer-and-Fuse) and `"compile"` (`torch.compile(backend="tpu")`). The loop uses AdamW with a OneCycle schedule, drops the last partial batch so shapes stay fixed, and only syncs with the host once per epoch.
5. **Compare the three modes.** Each one trains a fresh model from the same seed for 3 epochs.
6. **Full training run.** The fastest mode is retrained for 8 epochs, with a check that the compiled model's test accuracy matches the same weights evaluated eagerly.
7. **Results.** Loss and accuracy curves, a grid of test predictions, and per-class accuracy.

Mode comparison from the session run (TPU v5e, torch_tpu 0.2.0, batch 256):

| Mode | First step | ms/step | vs eager | Test acc (3 epochs) |
|---|---:|---:|---:|---:|
| eager | 5.38 s | 8.01 | 1.00x | 92.16% |
| fuse | 5.33 s | 24.32 | 0.33x | 92.04% |
| compile | 5.26 s | 3.56 | 2.25x | 92.12% |

`torch.compile` was the clear winner here. Defer-and-Fuse sped up the elementwise chain in notebook 01, but it was about 3x *slower* than plain eager on this full training loop, so it's worth measuring both on your own workload. The 8-epoch compiled run reached **93.7% test accuracy** at about 4.7 ms/step. Shirt was the hardest class (78.7%), and Trouser, Sandal and Bag were all near 99%.

### `04_TorchTPU_HuggingFace_LLM_Colab.ipynb`: running a Hugging Face LLM

Load a pretrained language model from Hugging Face, put its weights on the TPU, and generate text with Transformers. It follows [Hugging Face's TPU guide](https://huggingface.co/docs/transformers/v5.21.1/en/google_tpu).

1. **Check the environment.** Confirm `torch_tpu`, `transformers>=5.21.1,<6` and `accelerate>=1.10,<2` are installed, and install only what's missing.
2. **Verify the TPU.** Stop with a clear message if no TPU is attached.
3. **Load the model.** [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) in bf16 by default, with [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) available from a dropdown. Both are public, so no HF token is needed. The model is loaded with `device_map="tpu"` set explicitly, because `device_map="auto"` can leave it on the CPU, and the notebook asserts that every parameter is on the TPU.
4. **Generate a response.** Apply Qwen's chat template with thinking turned off, then call `model.generate()` using the model card's sampling settings and `cache_implementation="static"`. With a static cache, Transformers v5 compiles the decode step with the TPU backend automatically. A `USE_COMPILE` toggle turns this off if the compiler gives you trouble.
5. **Repeat the call.** Run the same prompt again to see the cost of the first compile.
6. **Try your own prompt.** An editable prompt cell, with a code-writing example.

Generation timings from the session run (Qwen3-0.6B, TPU v5e):

| Call | Generated tokens | Time | Tokens/s (incl. prefill) |
|---|---:|---:|---:|
| First call | 70 | 22.07 s | 3.2 |
| Repeat, same prompt | 78 | 1.24 s | 62.8 |
| New prompt | 77 | 20.50 s | 3.8 |

Almost all of the first call is compile time. Once compiled, the same prompt ran about 18x faster. The new prompt was slow again because a different prompt length means new shapes, which triggers another compile.

## Running the notebooks

1. Open a notebook in [Google Colab](https://colab.research.google.com/) with **File → Upload notebook**.
2. Go to **Runtime → Change runtime type → TPU** (v5e-1, or v6e-1 if available) and connect.
3. Run the cells from the top.

Current Colab TPU images already include `torch_tpu`. If it's missing, the notebooks install it with:

```bash
pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
```

The `--extra-index-url` keeps pip on the CPU build of `torch`; without it you can end up pulling the CUDA build. Notebook 04 also installs `transformers` and `accelerate` if they're missing or outside the supported versions. If an install changes any packages, use **Runtime → Restart session** and run again.

## Things worth knowing

- **Sync before you time anything.** TPU ops run asynchronously, so call `torch.accelerator.synchronize()` before reading the clock.
- **Don't call `.item()` every step.** Each call forces a host sync. Keep losses on the device and bring them back to the CPU once at the end.
- **Expect a slow first call.** The first run of a new op sequence (Defer-and-Fuse) or a compiled model includes compile time. Later calls hit the cache.
- **Keep input shapes fixed for `torch.compile`.** A new shape triggers a recompile. Drop the last partial batch when training. For LLM generation, a new prompt length or output limit can mean another compile.
- **Watch out for storage offsets too.** In notebook 03, slicing test batches as views out of one big tensor gave each batch a different `storage_offset`, and `torch.compile` recompiled for every batch. Cloning each batch into its own tensor fixed it.
- **Prefer `GroupNorm` over `BatchNorm` with `torch.compile` on torch_tpu 0.2.0.** BatchNorm's running statistics didn't seem to update under compile, which wrecked test accuracy (see notebook 03). Check whether this still happens on newer releases.
- **Defer-and-Fuse isn't always faster.** It helped a chain of elementwise ops but slowed down CNN training. Benchmark it against eager and `torch.compile` on your own workload.
- **Put Hugging Face models on the TPU explicitly.** Use `device_map="tpu"`, not `"auto"`. Leave the tokenized inputs on the CPU, since `generate()` moves what it needs onto the TPU, and use `cache_implementation="static"` so decoding can be compiled.
- **Load data without `torchvision` if you can.** Installing it on the TPU image can pull in a mismatched `torch`.
- **One process owns the TPU.** Don't initialise JAX or `torch_xla` in the same session.
- **Use `torch.accelerator` for device APIs.** From PyTorch 2.11 on, TorchTPU makes its backend-specific device APIs internal and points you to `torch.accelerator`.
- **Some APIs are still experimental.** `torch.tpu.get_device_properties`, `torch.tpu.precision` and `torch.tpu.set_eager_mode` print experimental warnings and may change between releases. Field names on the device properties already changed between 0.2.0 and 0.3.0.

## Where to go next

- Docs: https://torchtpu.readthedocs.io/ (VM and GKE setup, feature matrix, case studies)
- Repo: https://github.com/google-pytorch/torch_tpu
- Launch post: https://pytorch.org/blog/introducing-torchtpu/
- Multi-chip training: `dist.init_process_group(backend="tpu_dist")` with `torchrun` (needs a multi-chip TPU VM, so it won't run on a single Colab chip)
- Custom kernels: `torch.tpu.pallas.jax_op` wraps a Pallas kernel as a PyTorch op
- Serving: vLLM-TorchTPU and SGLang-TorchTPU
