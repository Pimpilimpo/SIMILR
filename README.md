# SIMILR: Single-Image Multi-Instance Joint 3D Object Reconstruction and Pose  Estimation Leveraging Recurrence
📄 [Project Website](https://pimpilimpo.github.io/projects/SIMILR/) |
 📝 [arXiv Paper](https://arxiv.org/abs/2606.14389)

## Abstract

  Joint 3D object reconstruction and 6D object pose estimation from a single image is an inherently ill-posed problem. In industrial settings, however, multiple instances of an object are often randomly arranged in bins, implicitly providing several views of the same object within a single image. We leverage this implicit multi-view geometry to jointly reconstruct the object in 3D and estimate the 6D pose of each visible object instance. To this end, we present SIMILR, a new Gaussian-Splatting-based approach that inverts the original Gaussian Splatting formulation: instead of rendering a single scene from multiple cameras, we render multiple object instances from a single camera. Our method relies on an instance segmentation and subsequent Structure from Motion initialization. In contrast to learned monocular depth estimation, we perform true geometry-based reconstruction from image evidence, mitigating hallucinations caused by training data priors, which is crucial in industrial applications that require reliable and verifiable geometric measurements. We evaluate SIMILR on synthetic and real bin-picking scenarios, and demonstrate accurate reconstruction of previously unseen objects as well as reliable pose estimation of individual instances.

---

<details>
<summary><b>1. Install the SIMILR environment</b></summary>

The core environment is a conda environment named `SIMILR`
(Python 3.11 + CUDA toolkit). Run the one-click setup script from the repo root:

```bash
git clone https://github.com/Pimpilimpo/SIMILR.git
cd SIMILR
bash SIMILR/setup.sh
```

This will:

1. Create the `SIMILR` conda environment.
2. Install PyTorch (CUDA 12.4 build) **first** — required because the CUDA
   extensions need `torch` present during their build.
3. Install the Python dependencies from `requirements.txt`.
4. Build the reflection CUDA submodules (`diff-surfel-rasterization_T`, `sv-probes`, `simple-knn`).
5. Build PyTorch3D from source (set `PYTORCH3D_SRC` if your source lives
   elsewhere).

> **Note:** `setup.sh` expects a CUDA-capable GPU and `nvcc` (installed by the
> conda `cuda-toolkit`). If your GPU driver supports a different CUDA version,
> edit the PyTorch `--index-url` in `setup.sh` accordingly.

Activate the environment:

```bash
conda activate SIMILR
```

</details>

---

<details>
<summary><b>2. Install Marigold-V2 (for normal estimation)</b></summary>

The preprocessing pipeline can attach surface-normal maps to the generated
datasets using [Marigold-V2](https://github.com/huawei-bayerlab/marigold-v2).
This is an **optional but recommended** step — the pipeline runs fine without
it if you skip normal estimation.


### 2.1 Clone the Marigold-V2 repository

Clone it into the repo root folder so the preprocessing scripts find
it at the expected default location:

```bash
git clone https://github.com/huawei-bayerlab/marigold-v2.git marigold-v2
```

The scripts expect the repository at
`<repo>marigold-v2` (i.e. `MARIGOLD_DIR`). If you clone it
elsewhere, set the `MARIGOLD_DIR` environment variable (see §3).

### 2.2 Create the Marigold-V2 conda environment

Marigold-V2 ships its own setup script. From the cloned repository:

```bash
cd marigold-v2
bash setup/setup_env.sh marigold-v2 cu128
```

This creates a conda environment named `marigold-v2` (Python 3.10) and installs
PyTorch + all Marigold-V2 dependencies in editable mode. Adjust `cu128` to the
CUDA wheel tag matching your driver if needed.

### 2.3 Download the model checkpoints

Marigold-V2 needs the Qwen-Image-Edit base model and the fine-tuned
depth/normals/albedo checkpoints. From the cloned repository:

```bash
cd marigold-v2
conda activate marigold-v2
python scripts/download_assets.py --assets-dir assets --skip-datasets
```

This downloads the checkpoints (several GB) into `marigold-v2/assets/`. The
`--skip-datasets` flag skips the large training datasets, which are not needed
for inference.

</details>

---

<details>
<summary><b>3. Path configuration</b></summary>

All paths used by the xyz preprocessing scripts are derived from a small set of
roots defined in `scripts/paths.py`.

| Variable | Default | Purpose |
|----------|---------|---------|
| `SIMILR_DATA_ROOT` | `<repo>/data` | Base folder for all input/output data (generated datasets, Marigold staging output). |
| `SIMILR_XYZ_DATA_ROOT` | `<SIMILR_DATA_ROOT>/xyzibd` | Base folder for the xyz (BOP) data. |
| `SIMILR_DUP_DATA_ROOT` | `<SIMILR_DATA_ROOT>/Dup` | Base folder for the Dup data. |
| `MARIGOLD_DIR` | `<repo>/marigold-v2` | Folder containing the Marigold-V2 repository. |
| `MARIGOLD_PYTHON` | `<conda-base>/envs/marigold-v2/bin/python` | Python interpreter of the Marigold-V2 conda env. |
| `MARIGOLD_OUT_ROOT` | `<SIMILR_DATA_ROOT>/output/marigold_v2` | Where Marigold stages its predictions. |

If your data lives elsewhere, export the relevant root(s) before
running the scripts:

```bash
export SIMILR_DATA_ROOT=/path/to/output/root
export SIMILR_XYZ_DATA_ROOT=/path/to/xyz/data
export SIMILR_DUP_DATA_ROOT=/path/to/dup/data
```

</details>

---

<details>
<summary><b>4. Preprocess xyz data</b></summary>

Download the XYZ-IBD data from the [website](https://xyz-ibd.github.io/). 
Edit the `DATASETS` list in
`scripts/xyz_data_preprocessing_main.py` to select which xyz
scenes + images to process, then run:

```bash
conda activate SIMILR
python scripts/xyz_data_preprocessing_main.py
```

Each entry creates a dataset folder under `SIMILR_DATA_ROOT` with `images/`,
`mask_visib_gt/`, `mask_gt/` and `transforms*.json`, then runs Marigold-V2
normal inference and attaches the normal map (`normal_path`) to the transforms.

You can also call the pipeline programmatically:

```python
from xyz_data_preprocessing import create_dataset_from_xyz, run_marigold_normals

out = create_dataset_from_xyz(
    xyz_base_folder=DATA_ROOT / "xyzibd/val",
    scene="000005",
    image_name="35",
    folder_out=DATA_ROOT / "000005_35",
)
run_marigold_normals(out)
```

</details>

---

<details>
<summary><b>5. Preprocess Dup data</b></summary>

Download the Dup dataset by following the instructions on the [website](https://huggingface.co/datasets/TianhangCheng7/DuplicateSingleImage).

The Dup preprocessing script converts initialization of Dup into transforms.json files.

```bash
conda activate SIMILR
python scripts/dup_data_preprocessing.py
```

By default it processes every object under `DUP_DATA_ROOT/train_split` (set
`SIMILR_DUP_DATA_ROOT` to override the Dup data root) and writes a
`moomins_format/` folder per object. To process a subset, or skip Marigold
normals / GT transforms / the upsampled `10k.ply`:

```bash
python scripts/dup_data_preprocessing.py \
    --objects airplane box --no_normals --no_gt_transforms --no_10k
```
</details>

---

<details>
<summary><b>6. Train</b></summary>
Train our reformulated GS pipeline on Dup like so:

```bash
python sphericalvoronoi/reflections/train.py \
    -s <dataset_folder> \
    -m <output_folder> \
    --use_pretrain_normal \
    --pose_optimization \
    --use_colmap_poses
```
To train on XYZ-IBD in an oracle experiment, use noisy GT poses:

```bash
python sphericalvoronoi/reflections/train.py \
    -s <dataset_folder> \
    -m <output_folder> \
    --use_pretrain_normal \
    --pose_optimization \
    --pose_noise_rot_deg 5 \
    --pose_noise_trans_cm 3\
    --lambda_instance_mask 10
```
Custom datasets can be prepared for processing with SIMILR with the SfD initializaion, or derived from GT. 

</details>

---
<details>
<summary><b>7. Mesh Extraction</b></summary>

To extract the mesh of the canonical instance, use:
```bash
python scripts/extract_mesh_from_ply.py \
            --ply_path /path/to/ply \
            --n_cameras 100 \
            --sdf_trunc 0.009 \
            --voxel_size 0.004 \
            --output_dir path/to/output 

 ```

For XYZ, we chose sfd_trunc of 0.003 and voxel_size if 0.0004 due to smaller scale. 

</details>

---

<details>
<summary><b>8. Evaluation</b></summary>

TODO

</details>

---
## Acknowledgements
This repo builds upon the following great repos:
- [Spherical Voronoi](https://sphericalvoronoi.github.io/)
- [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting)
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [Structure from Duplicates](https://github.com/Tianhang-Cheng/SfD)
- [Marigold V2](https://github.com/huawei-bayerlab/marigold-v2)

---
## License
Note, that while our modifications are licensed under the MIT license, third party components (e.g. 3DGS, Spherical Voronoi, ...) keep their original license.

---
## Citation 
```bibtex
@misc{langendörfer2026similrsingleimagemultiinstancejoint,
      title={SIMILR: Single-Image Multi-Instance Joint 3D Object Reconstruction and Pose Estimation Leveraging Recurrence}, 
      author={Robert Langendörfer and Markus Hillemann and Markus Ulrich},
      year={2026},
      eprint={2606.14389},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.14389}, 
}
```