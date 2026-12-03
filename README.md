# STrOMAE: Shared Transformer Orchestrator MAE

A unified fine-tuning framework for multimodal video understanding, built on VideoMAE. Originally developed for the MammAlps wildlife monitoring dataset and The EPFL Smart Kitchen. The framework is fully data-driven: adding a new dataset or modality combination requires no changes to the model or training loop.

Supported modalities: **video**, **audio**, **segmentation maps**, **3D pose**, and multiple camera views.

---

## Installation

Requires Python 3.9–3.11 and an NVIDIA GPU. stromae is built and tuned for GPU training: the defaults (`device: cuda`, ViT-L, batch size 64, 10 data-loader workers) assume one. It will start on CPU if you set `device: cpu`, but training even a small model is far too slow to be useful there.

```bash
conda create --name stromae python=3.11
conda activate stromae

# install PyTorch matching your CUDA version (not pulled in automatically)
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1

pip install stromae
# optional: DeepSpeed support (`enable_deepspeed: true`)
pip install "stromae[deepspeed]"
```

For development, install from a clone of the repository with `pip install -e .` instead.

---

## Pretrained backbone

Download the VideoMAE ViT-B and ViT-L pretrained weights used as initialization:

```bash
mkdir pretrained_models && cd pretrained_models
wget https://huggingface.co/OpenGVLab/InternVideo1.0/resolve/main/internvideomae_classification/vit_b_hybrid_pt_800e.pth

wget https://huggingface.co/OpenGVLab/InternVideo1.0/resolve/main/internvideomae_classification/vit_l_hybrid_pt_800e_k700_ft.pth
```

---

## Datasets

### MammAlps (SNP)

Data is available on [Zenodo](https://doi.org/10.5281/zenodo.15040901):

```bash
wget https://zenodo.org/records/15040901/files/mammalps_v1.zip
unzip mammalps_v1.zip -d ./mammalps/
```

Expected structure under the dataset root:

```
mammalps/
├── clips/          # .mp4 clip files
├── audios/         # .wav clip files
├── segmaps/        # .mp4 segmap files
└── metadata/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

### The EPFL Smart Kitchen

Data is available on [Zenodo](https://zenodo.org/records/15535461).

---

## Running experiments

`stromae`'s public API is deliberately small: `stromae.init(...)` and the two methods on the object it returns. Write one YAML file with a `dataset:` section and a `training:` section (see [TUTORIAL.md](https://github.com/amathislab/StroMAE/blob/main/TUTORIAL.md)) and go:

```python
import stromae

opt = stromae.init(path_config="my_run.yaml")
opt.finetune()
```

Sweeping hyperparameters reuses the same object — each `finetune()` call writes to its own automatically-numbered subdirectory under `output_dir`, so nothing overwrites a previous run:

```python
results = []
for lr in [1e-4, 5e-5, 1e-5]:
    opt.update_params(lr=lr)
    results.append(opt.finetune())  # dict of every hyperparameter used, incl. dataset + output_dir
```

`results` is a list of dicts — one row per run, directly usable as `pandas.DataFrame(results)`.

Everything below `init`/`update_params`/`finetune` — the `TrainingConfig`/`DatasetConfig` classes and the CLI — is implementation `Run` is built on top of, not part of the advertised API.

For multi-GPU, launch the same script with `torchrun --nproc_per_node=<N> your_script.py`.

### Ready-to-run example scripts

The package ships one script per dataset, each built on top of a YAML config that also ships with the package. Copy them somewhere you can edit them:

```bash
stromae-examples ./my_stromae   # writes ./my_stromae/examples/*.py and ./my_stromae/configs/*.yaml
```

`stromae.config.example_config("mammalps_vas")` returns the path of a packaged config. `stromae.init(path_config, **overrides)`'s overrides only ever reach `training:` fields, not the real filesystem paths in `dataset:` — so pointing a checked-in shape at your own data needs both halves overridden explicitly:

```python
import dataclasses
from stromae.config import RunConfig
from stromae.run import Run

run_cfg = RunConfig.from_file("my_stromae/configs/mammalps_vas.yaml")
dataset_config = dataclasses.replace(run_cfg.dataset, video_path="...", anno_path="...")
training_config = dataclasses.replace(run_cfg.training, output_dir="...", lr=8e-4)
Run(dataset=dataset_config, training=training_config).finetune()
```

This is the pattern the example scripts below use. Reach for it whenever an existing config needs to point at your own data; use plain `stromae.init()` when the YAML already has real paths baked in.

| Script | Dataset | Modalities |
|---|---|---|
| `mammalps_training.py` | MammAlps SNP | video + audio + segmap |
| `esk_full_training.py` | The EPFL Smart Kitchen | video + body pose |

Set the paths at the top of a script, then run it:

```bash
python my_stromae/examples/mammalps_training.py
```

### CLI (alternative)

`python -m stromae.finetuning --config_path my_run.yaml`, or via the `stromae-finetune` console script installed with the package. There is no other CLI flag — every parameter comes from the YAML file or its dataclass default. See [TUTORIAL.md](https://github.com/amathislab/StroMAE/blob/main/TUTORIAL.md).

---

## Extracting encoder features

After training, you can extract the encoder representations for all clips and save them as `.npy` files for use in downstream tools such as [DLC2Action](https://github.com/AlexEMG/DLC2Action). Set `resume`, `extract_features: true`, and `features_output` in your run YAML's `training:` section, then:

```bash
python -m stromae.finetuning --config_path my_extract.yaml
```

or via the `extract_features_esk.py` example script (see `stromae-examples` above).

Output is written to `--features_output` (defaults to `<output_dir>/features`), organized by split:

```
features/
  train/
    <track_or_session_id>.npy   # shape (n_clips, 768), sorted by start time
    ...
  val/
  test/
```

Each file contains the 768-dim encoder output for all clips belonging to one animal track (MammAlps) or cooking session (ESK), in temporal order. See [TUTORIAL.md](https://github.com/amathislab/StroMAE/blob/main/TUTORIAL.md) for details.

### Per-tracked-individual features (MammAlps / ChimpACT)

For the tracking-JSON-based workflow (crop each tracked individual out of the raw video, encode, save one dense per-track `.npy` file), use `extract_features` from `stromae.feature_extraction`:

```python
from stromae.feature_extraction import extract_features

configs = dict(
    data_path="/path/to/dense_annotations",  # JSON tracking files
    video_path="/path/to/raw_videos",
    output_dir="/path/to/save/features",
    ckpt_path="/path/to/checkpoint.pth",
    model="vit_large_patch16_224",
)
extract_features(configs, dataset="mammalps", modality="video")
```

`dataset` is one of `"mammalps"`, `"chimpact"`; `modality` is `"video"` or `"audio"` (audio only for `"mammalps"`). See the `extract_features_mammalps.py` example script.

---

## Adding a custom dataset

See [TUTORIAL.md](https://github.com/amathislab/StroMAE/blob/main/TUTORIAL.md) for a step-by-step guide covering:

- CSV format and required columns
- Writing a run YAML (modalities, heads, loss types)
- Launching a training run
- Running an overfitting sanity check
- Adding a new modality type

---

## Citation

If you use this framework, please cite the MammAlps paper and the The EPFL Smart Kitchen paper:

```bibtex
@article{gabeff2025mammalps,
  title={MammAlps: A multi-view video behavior monitoring dataset of wild mammals in the Swiss Alps},
  author={Gabeff, Valentin and Qi, Haozhe and Flaherty, Brendan and Sumb{\"u}l, Gencer and Mathis, Alexander and Tuia, Devis},
  journal={arXiv preprint arXiv:2503.18223},
  year={2025}
}

@misc{bonnetto2025epflsmartkitchen30,
    title={EPFL-Smart-Kitchen-30: Densely annotated cooking dataset with 3D kinematics to challenge video and language models}, 
    author={Andy Bonnetto and Haozhe Qi and Franklin Leong and Matea Tashkovska and Mahdi Rad and Solaiman Shokur and Friedhelm Hummel and Silvestro Micera and Marc Pollefeys and Alexander Mathis},
    year={2025},
    eprint={2506.01608},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2506.01608}, 
}
```

---

## License

stromae is released under the [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/) license ([LICENSE](https://github.com/amathislab/StroMAE/blob/main/LICENSE)): you may use, share and adapt it with attribution, for non-commercial purposes only. It builds on VideoMAE and AudioMAE, both under the same license; files derived from other projects credit them in their headers.

---

## Acknowledgements

This codebase is based on [TIM](https://github.com/JacobChalk/TIM/tree/main/feature_extractors/VideoMAE) and the original [VideoMAE](https://github.com/MCG-NJU/VideoMAE). We thank the authors for sharing their work.
