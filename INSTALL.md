# Installation

## What you need

- [uv](https://docs.astral.sh/uv/) and git.
- A CUDA GPU for the model steps. The lock pins torch 2.13 with the CUDA 12.9 wheels (`pytorch-cu129` index), the
  torch BetterRobot and BetterHuman are developed on.
- [BetterRobot](https://github.com/rihat99/BetterRobot) and [BetterHuman](https://github.com/rihat99/BetterHuman)
  need no checkout: `[tool.uv.sources]` of `pyproject.toml` pins each to a git revision of its `dev` branch.

## 1. Clone with submodules

```bash
git clone --recurse-submodules https://github.com/rihat99/BetterVideoReconstruction.git
cd BetterVideoReconstruction
```

In a clone without them: `git submodule update --init --recursive`. Under `third_party/`:

| folder | what it is |
|---|---|
| `sam3`, `vggt-omega`, `sam-3d-body`, `sapiens2`, `geocalib` | the models of the steps `sam3`, `vggt`, `sam3d`, `sapiens`, `gravity` (submodules) |

## 2. Build the environment

```bash
uv sync --managed-python
```

This makes `.venv` with a uv-managed CPython 3.12 (`xtcocotools` builds a C extension, which fails on a system
Python without headers) and installs the lock: torch, BetterRobot and BetterHuman, the `third_party/` packages
editable (`sam3`, `sapiens`, `vggt-omega`, `geocalib`), and the dependencies of SAM 3D Body, listed in
`pyproject.toml` because that submodule has no `pyproject.toml` of its own. For the same reason SAM 3D Body goes on
the path by hand, once:

```bash
echo "$PWD/third_party/sam-3d-body" > "$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/sam-3d-body.pth"
```

A later `uv sync` keeps that file.

## 3. Body models

BetterHuman reads the licensed body models from `$BETTERHUMAN_MODELS_DIR`; set it (BetterHuman's `docs/install.md`
gives the layout). BVR needs:

- `smplx/SMPLX_NEUTRAL.npz`: every step loads the neutral body, so `[smplx].gender` stays `"neutral"`;
- `MHR/converted/mhr_lod1.npz`, the MHR body the `smplx` step converts from. BetterHuman's converter
  (`tools/convert/mhr/` in BetterHuman) makes it once, in that tool's own environment with pymomentum; BVR's
  environment has no pymomentum.

## 4. Model weights

Each model step downloads its weights on first use into the Hugging Face cache (GeoCalib into torch's hub cache). The
repositories marked gated need access: request it on the model's page, where the authors approve each request by
hand, then log in once with `uv run hf auth login`. A config key points a step at a local copy instead.

| step | weights | local copy |
|---|---|---|
| `sam3` | `facebook/sam3` (`sam3.pt`), gated | `[sam3].checkpoint`, for the video tracker only: the grounding model always reads `facebook/sam3` through the cache |
| `vggt` | `facebook/VGGT-Omega` (`vggt_omega_1b_512.pt`), gated | `[vggt].checkpoint`, a `.pt` file |
| `sapiens` | `facebook/sapiens2-pose-5b` (`sapiens2_5b_pose.safetensors`, 19 GB) | `[sapiens].checkpoint_root`, holding `pose/sapiens2_5b_pose.safetensors` |
| `sam3d` | `facebook/sam-3d-body-dinov3`, gated; its snapshot carries the TorchScript MHR body the step runs | `[sam3d].hf_repo` |
| `gravity` | GeoCalib's `pinhole` or `distorted` weights from its GitHub release | `[gravity].weights` picks one |

The `sam3d` step also fetches code: SAM 3D Body builds its DINOv3 backbone with `torch.hub.load`, which downloads the
default branch of `facebookresearch/dinov3` from GitHub into torch's hub cache on first use. The backbone's weights
come from the SAM 3D Body checkpoint.

## 5. Environment variables

| variable | meaning | default |
|---|---|---|
| `BVR_DATA_ROOT` | the data root: `examples/` and the datasets | the folder `data` beside the repository; an error if that does not exist |
| `BETTERHUMAN_MODELS_DIR` | the body models of section 3 | none |
| `CUDA_VISIBLE_DEVICES` | the GPU a step runs on (`[run].device = "cuda"`); empty for the CPU tests | every GPU |
| `BETTER_ROBOT_CHROME`, `BETTER_ROBOT_FFMPEG` | a headless Chromium and an ffmpeg for the viewer's `--record` (ffmpeg only for `.mp4`) | found on `PATH` |

## 6. Check

```bash
uv run python -c "import better_robot, better_human, bvr, bvr_datasets, sam3, sam_3d_body, sapiens, vggt_omega, geocalib"
CUDA_VISIBLE_DEVICES= uv run pytest tests -q
```

The import prints `Momentum is not enabled`: SAM 3D Body's warning that it runs its TorchScript MHR body, which is
what BVR wants.

## Notes

- `sam3` and `vggt-omega` pin `numpy<2`, BetterRobot needs `numpy>=2.0`; `[tool.uv] override-dependencies` forces
  `numpy>=2.0`, which all three run with.
- `xtcocotools` needs numpy and cython at build time: `[tool.uv.extra-build-dependencies]`.
- To move to newer BetterRobot or BetterHuman commits, change their `rev` in `[tool.uv.sources]` and run
  `uv sync --managed-python`, which updates `uv.lock`. BetterHuman pins BetterRobot too, and uv refuses two revisions
  of one package, so BetterHuman's pin of BetterRobot must name the same revision.
