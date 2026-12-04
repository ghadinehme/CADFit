<div align="center">

## CADFit: Precise Mesh-to-CAD Program Generation with Hybrid Optimization

> Ghadi Nehme<sup>1</sup>, Eamon Whalen<sup>2</sup>, Faez Ahmed<sup>1</sup> <br>
> <sup>1</sup>Massachusetts Institute of Technology  
> <sup>2</sup>Siemens Digital Industries Software

[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b.svg)](https://arxiv.org/abs/2605.01171) [![Project Page](https://img.shields.io/badge/Project-Website-green)](https://ghadinehme.github.io/cadfit.github.io/) [![HuggingFace](https://img.shields.io/badge/🤗-Model-yellow)](https://huggingface.co/ghadinehme/CADFit) [![YouTube](https://img.shields.io/badge/YouTube-Video-red?logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=YBYm-moWSEs) [![CADStudio](https://img.shields.io/badge/CADStudio-Repo-blue?logo=github&logoColor=white)](https://github.com/ghadinehme/CADStudio)

</div>

<div align="center">
  <img src="assets/showcase.png" width="900"/>
</div>



---

## Introduction

**CADFit** is a hybrid optimization-based framework that recovers complex, editable CAD construction sequences from watertight meshes by incrementally fitting and validating parametric operations using geometric feedback. Rather than predicting programs in a single forward pass, CADFit formulates reconstruction as an explicit **IoU-driven optimization over executable CAD programs**, supporting a rich operator set (extrusions, revolutions, fillets, chamfers) composed using Boolean union and cut.

---

## Key Features

- **Rich operator set.** `Extrude`, `Revolve`, `Fillet`, `Chamfer`, `Union`, `Cut` — far beyond sketch-and-extrude pipelines.
- **IoU-driven optimization, kernel-validated.** Every candidate is built through CadQuery; the optimizer maximizes the same volumetric IoU it reports. Invalid Ratio = **0** on every benchmark slice.
- **Compact construction sequences.** Backward marginal pruning produces shorter, cleaner programs than the originals, giving higher-quality supervision for downstream learning models.
- **Iterative residual refinement.** Positive and negative residuals are reconstructed with the same pipeline and composed with `Union` / `Cut`, until residual volume falls below tolerance.
- **Modality-agnostic.** The same algorithm handles meshes from STL exports, point clouds, or images-to-3D models (we use Hunyuan3D) — no retraining.

---

## Qualitative Mesh-to-CAD Results

<div align="center">
  <img src="assets/mesh_results.png" width="1000">
</div>

DeepCAD, Fusion360, and ABC (easy/medium/hard). CADFit produces a valid, editable CAD program on every input where baselines either output `Invalid` or visibly diverge from the target geometry.

---

## Multimodal Image-to-CAD

CADFit is agnostic to where the mesh comes from. Pairing it with a pretrained image-to-3D model — we use [Hunyuan3D](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) — and standard post-processing (watertight enforcement, Taubin smoothing, mesh decimation) gives a fully end-to-end **image-to-CAD** pipeline.

<div align="center">
  <img src="assets/photos_to_cad.png" width="1000">
</div>

---

## Example CadQuery Output

Every CADFit run emits an executable Python script that reproduces the solid in CadQuery:

<div align="center">
  <img src="assets/cadquery_code.png" width="1000">
</div>

---

## Quick Start

```bash
conda create -n cadfit-env python=3.10 && conda activate cadfit-env
pip install -r requirements.txt
```

Reconstruct every STL in a folder:

```bash
python run_pipeline.py <input_folder>
```

Outputs land in `<input>_runs/<stl_id>/` (override with `--output-folder OUT`):

```
<input>_runs/<stl_id>/
├── best_greedy_parallel_iterative.stl   # final reconstruction
├── best_greedy_parallel_iterative.py    # equivalent CadQuery program
└── final_iou.json                       # { final_iou, duration, ... }
```

Common flags:

| flag | effect |
|---|---|
| `--max-iterations N` | residual cut/union refinement passes (default `1`) |
| `--skip-existing` | resume — skip STLs whose `final_iou.json` exists |
| `--fillet-chamfer` | enable per-edge fillet/chamfer pass (off by default) |
| `--limit N`, `--start-from FILE.stl` | narrow the input list |

For best throughput on a multi-core box, raise the inner worker pool:

```bash
CADFIT_INNER_WORKERS=25 python run_pipeline.py abc_hard
```

Call from Python directly:

```python
from run_pipeline import process_single_stl
process_single_stl("abc_hard/00013080.stl",
                    folder_name="abc_hard_runs",
                    max_iterations=1)
```

---

## More from this line of work

| Project | Links |
|---|---|
| 🤖 **[RoboBuilder](https://github.com/ghadinehme/RoboBuilder)**: coding agents design robots that are built and tested in the real world | [project page](https://ghadinehme.com/robobuilder.github.io/) |
| 📐 **[StepCAD](https://github.com/ghadinehme/StepCAD)** (NeurIPS 2026): mesh → editable CAD with an LLM policy + tree search | [project page](https://ghadinehme.com/stepcad.github.io/) |
| 🎬 **[VideoCAD](https://github.com/ghadinehme/VideoCAD)** (NeurIPS 2025): learning CAD UI interactions from 41K+ videos | [project page](https://ghadinehme.com/videocad.github.io/) |
| 🚗 **[LAMP](https://github.com/ghadinehme/LAMP)** (ICML 2026): parameter-controlled 3D generation from few examples | [project page](https://ghadinehme.com/lamp.github.io/) |

Follow updates: [ghadinehme.com](https://ghadinehme.com) · [X @GhadiNehme123](https://x.com/GhadiNehme123) · [LinkedIn](https://www.linkedin.com/in/ghadi-nehme/)

---

## Citation

If you find our work helpful, please consider citing:

```bibtex
@inproceedings{nehme2026cadfit,
  title={CADFit: Precise Mesh-to-CAD Program Generation with Hybrid Optimization},
  author={Nehme, Ghadi and Whalen, Eamon and Ahmed, Faez},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year={2026}
}
```

---

## License

Released under the **Creative Commons Attribution-NonCommercial 4.0 International** (CC BY-NC 4.0) license — free for academic and research use; see [LICENSE](LICENSE) for full terms.

A provisional patent application has been filed covering the CADFit method. Commercial licensing inquiries: `ghadi@mit.edu`.

---

## Contact

For questions, issues, or collaboration, please contact: `ghadi@mit.edu`

---
