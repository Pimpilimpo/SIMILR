#!/usr/bin/env bash
# =============================================================================
# SIMILR— One-click setup script
#
# Creates the conda environment, installs Python dependencies, and builds the
# CUDA submodules required by the reflection component.
#
# Usage:
#   bash setup.sh
#
# Requirements:
#   - conda (Miniconda or Anaconda) installed and on PATH
#   - A CUDA-capable GPU with a driver that supports CUDA 11.8+
#   - nvcc (CUDA toolkit) available, or installed via conda below
# =============================================================================
# NOTE: We intentionally do NOT use `set -u` (nounset) here. Conda's
# activate/deactivate shell scripts reference unbound variables (e.g.
# _CONDA_PYTHON_SYSCONFIGDATA_NAME_USED), which would cause the script to exit
# prematurely under `set -u`.
set -eo pipefail

# Resolve the directory this script lives in, so it works regardless of where
# it is invoked from (e.g. `bash setup.sh` from the repo root).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

ENV_NAME="SIMILR"
PYTHON_VERSION="3.11"

echo "=============================================="
echo " SIMILR setup"
echo "=============================================="

# ---------------------------------------------------------------------------
# 1. Create the conda environment
# ---------------------------------------------------------------------------
if conda env list | grep -q "${ENV_NAME}"; then
    echo "[1/5] Conda env '${ENV_NAME}' already exists — skipping creation."
else
    echo "[1/5] Creating conda env '${ENV_NAME}' (Python ${PYTHON_VERSION})..."
    conda create -y -n "${ENV_NAME}" python=${PYTHON_VERSION} cuda-toolkit pip
fi

# Activate the environment
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

# ---------------------------------------------------------------------------
# 2. Install PyTorch (CUDA 12.4 build)
#    This must match the nvcc version installed by the conda cuda-toolkit
#    package (12.9). PyTorch's CUDA extension build checks that nvcc is
#    compatible with the CUDA version PyTorch was compiled with.
#    Change the index-url if your driver supports a different CUDA version.
# ---------------------------------------------------------------------------
echo "[2/5] Installing PyTorch (CUDA 12.4)..."
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124

# ---------------------------------------------------------------------------
# 3. Install Python dependencies
#    --no-build-isolation lets the CUDA extensions (nvdiffrast, etc.) see the
#    PyTorch installed in step 2 during their build.
# ---------------------------------------------------------------------------
echo "[3/5] Installing Python dependencies from requirements.txt..."
pip install --no-build-isolation -r "${SCRIPT_DIR}/requirements.txt"

# ---------------------------------------------------------------------------
# 4. Build the reflection CUDA submodules
#    --no-build-isolation is required: these setup.py files import torch at
#    module load time, so torch must be visible in the build environment.
# ---------------------------------------------------------------------------
echo "[4/5] Building reflection submodules..."
cd "${SCRIPT_DIR}/reflections"
pip install --no-build-isolation -e submodules/diff-surfel-rasterization_T
pip install --no-build-isolation -e submodules/sv-probes
# simple-knn is a namespace package (no __init__.py), so an editable (-e)
# install does not resolve it. It must be a regular install.
pip install --no-build-isolation submodules/simple-knn
cd "${SCRIPT_DIR}"

# simple_knn._C links directly against PyTorch's C++ shared libraries
# (libc10.so, libtorch_cpu.so). Add torch's lib dir to LD_LIBRARY_PATH so the
# extension can find them at runtime.
TORCH_LIB="$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
export LD_LIBRARY_PATH="${TORCH_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "[setup] Added torch lib dir to LD_LIBRARY_PATH: ${TORCH_LIB}"

# ---------------------------------------------------------------------------
# 5. Build PyTorch3D from source
#    PyTorch3D has no pip wheel; it must be built against the installed torch.
#    Set PYTORCH3D_SRC to the source directory (defaults to a location inside
#    this repo, e.g. reflections/submodules/pytorch3d).
# ---------------------------------------------------------------------------
PYTORCH3D_SRC="${PYTORCH3D_SRC:-${SCRIPT_DIR}/reflections/submodules/pytorch3d}"
if [ -d "${PYTORCH3D_SRC}" ]; then
    echo "[5/5] Building PyTorch3D from ${PYTORCH3D_SRC}..."
    pip install iopath
    cd "${PYTORCH3D_SRC}"
    pip install --no-build-isolation -e .
    cd "${SCRIPT_DIR}"
else
    echo "[5/5] WARNING: PyTorch3D source not found at ${PYTORCH3D_SRC}."
    echo "         Install it manually (see https://github.com/facebookresearch/pytorch3d)."
fi

echo ""
echo "=============================================="
echo " Setup complete! Activate with:"
echo "   conda activate ${ENV_NAME}"
echo ""
echo " Note: If PyTorch3D was not installed above, install it from source:"
echo "   pip install iopath"
echo "   cd <pytorch3d-source> && pip install --no-build-isolation -e ."
echo "=============================================="
