# CLAUDE.md — PhysicsNeMo MPS Port

## Project Overview

This is a fork of [NVIDIA PhysicsNeMo](https://github.com/NVIDIA/physicsnemo) — a deep learning framework for AI-driven multi-physics systems. The goal of this fork is to add **Apple Silicon MPS (Metal Performance Shaders)** backend support alongside the existing CUDA and CPU backends.

## Repository Structure

```
physicsnemo-mps/
├── physicsnemo/                # Main library source
│   ├── distributed/            # Distributed training (DistributedManager singleton)
│   │   ├── manager.py          # CRITICAL: Central device/distributed management
│   │   └── config.py           # Process group configuration
│   ├── models/                 # 24+ model architectures (afno, graphcast, fno, etc.)
│   ├── nn/                     # Neural network modules
│   │   └── module/
│   │       └── layer_norm.py   # Dynamic LayerNorm selection (TE vs PyTorch)
│   ├── utils/
│   │   ├── memory.py           # CUDA RMM memory management
│   │   └── checkpoint.py       # Checkpoint load/save with device mapping
│   ├── datapipes/              # Data loading pipelines
│   ├── deploy/                 # ONNX deployment
│   ├── diffusion/              # Diffusion model utilities
│   ├── domain_parallel/        # Domain parallelism (NCCL-dependent)
│   └── experimental/           # Experimental features (APEX-dependent)
├── test/                       # 209 test files, pytest-based
│   ├── conftest.py             # Device fixtures, seed management
│   └── models/conftest.py      # TE/LayerNorm fixtures
├── examples/                   # Training examples with Hydra configs
└── pyproject.toml              # Dependencies, entry points
```

## Key Architecture Decisions

### Device Management: `DistributedManager` Singleton
- **File**: `physicsnemo/distributed/manager.py`
- All device selection flows through this singleton class
- Current logic (line 104): `torch.device("cuda:0" if torch.cuda.is_available() else "cpu")`
- MPS must be added as a third option in the device fallback chain: CUDA → MPS → CPU
- Properties: `device`, `cuda`, `rank`, `world_size`, `local_rank`, `distributed`

### Communication Backends
- CUDA: uses NCCL backend
- CPU: uses Gloo backend
- MPS: must use Gloo (NCCL not available on macOS)

### Optional CUDA-Only Dependencies
These are unavailable on MPS and must be gracefully handled:
- **Transformer Engine (TE)**: Used in `layer_norm.py`, controlled by `PHYSICSNEMO_FORCE_TE` env var
- **APEX**: FusedLayerNorm in `experimental/models/dit/layers.py`
- **RMM**: GPU memory pooling in `utils/memory.py`, controlled by `PHYSICSNEMO_DISABLE_RMM` env var
- **nvtx**: NVIDIA profiling markers

## MPS Porting Strategy

### Priority Order for Modifications

1. **`physicsnemo/distributed/manager.py`** (CRITICAL)
   - Add `torch.backends.mps.is_available()` check to device selection
   - Device fallback: CUDA → MPS → CPU
   - Add `_mps` property alongside `_cuda`
   - Fix `local_rank` computation (uses `torch.cuda.device_count()` which returns 0 on MPS)
   - Skip `torch.cuda.set_device()` / `torch.cuda.empty_cache()` on MPS
   - Backend: return "gloo" for MPS in `get_available_backend()`
   - `initialize_mesh()`: pass "mps" as device_type when on MPS

2. **`physicsnemo/nn/module/layer_norm.py`**
   - Ensure TE is disabled when on MPS (falls back to `nn.LayerNorm`)

3. **`physicsnemo/utils/memory.py`**
   - Skip RMM setup on MPS

4. **`test/conftest.py`**
   - Add `"mps"` to device fixture params when MPS is available

5. **Examples / training scripts**
   - Update `autocast("cuda", ...)` → `autocast(device_type, ...)`
   - Update `torch.cuda.amp.GradScaler` → `torch.amp.GradScaler`

### Known MPS Limitations
- No multi-GPU / multi-process distributed training (single device only)
- No NCCL support — Gloo only
- Limited AMP support (no float16 GradScaler; bfloat16 may work on M3+)
- Some PyTorch ops not yet implemented on MPS backend
- `torch.compile()` has limited MPS support

### Device Type Helper Pattern
When modifying code, use this pattern for device type detection:
```python
def get_device_type(device: torch.device) -> str:
    """Get device type string for autocast, DeviceMesh, etc."""
    if device.type == "cuda":
        return "cuda"
    elif device.type == "mps":
        return "mps"
    return "cpu"
```

## Build & Test

```bash
# Install in development mode
pip install -e ".[dev]"

# Run tests (single device)
pytest test/

# Run specific model tests
pytest test/models/

# Test markers
pytest --multigpu-dynamic test/   # Multi-GPU dynamic (not applicable to MPS)
pytest --multigpu-static test/    # Multi-GPU static (not applicable to MPS)
```

## Environment Variables
- `PHYSICSNEMO_FORCE_TE` — Force Transformer Engine on/off (`true`/`false`)
- `PHYSICSNEMO_DISABLE_RMM` — Disable RMM memory manager (`True`)
- `PHYSICSNEMO_DISTRIBUTED_INITIALIZATION_METHOD` — Force init method (`ENV`, `SLURM`, `OPENMPI`)
- `MASTER_ADDR`, `MASTER_PORT` — Distributed training address/port

## Key Patterns in the Codebase

### Device Movement
```python
# Most common pattern — uses DistributedManager.device
model = model.to(self.dist.device)
tensor = tensor.to(self.dist.device)
```

### CUDA Guard Blocks (need MPS equivalents)
```python
if torch.cuda.is_available():
    torch.cuda.set_device(manager.device)
    torch.cuda.empty_cache()
```

### Test Device Fixture
```python
# test/conftest.py — parametrized over available devices
@pytest.fixture(params=["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def device(request):
    return request.param
```

## Branch Info
- **Branch**: `mps-development`
- **Base**: `main`
- **Python**: >=3.11, <3.14
- **PyTorch**: >=2.4.0
