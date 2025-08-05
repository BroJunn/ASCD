# 🌋 ASCD: Attention-Steerable Contrastive Decoding for Reducing Hallucination in MLLM

[![arXiv](https://img.shields.io/badge/arXiv-2506.14766-df2a2a.svg?style=for-the-badge)](https://arxiv.org/abs/2506.14766)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-EE4C2C.svg?style=for-the-badge&logo=pytorch)](https://pytorch.org/get-started/locally/)
[![Python](https://img.shields.io/badge/python-3.10-blue?style=for-the-badge)](https://www.python.org)
[![License](https://img.shields.io/github/license/TRI-ML/prismatic-vlms?style=for-the-badge)](LICENSE)

<hr style="border: 2px solid gray;"></hr>
 

Official implementation for ASCD.

## Latest Updates
- [2025-08-05] Initial release

## Abstract
We propose Attention-Steerable Contrastive Decoding (ASCD): ASCD combines (i) positive steering, which amplifies automatically mined text-centric heads—stable within a model and robust across domains—with (ii) negative steering, which dampens on-the-fly identified critical visual tokens. The method incurs negligible runtime/memory overhead and requires no additional training. Across five MLLM backbones and three decoding schemes, ASCD reduces hallucination on __POPE__, __CHAIR__, and __MMHal-Bench__ by up to 38.2\% while improving accuracy on standard VQA benchmarks, including __MMMU__, __MM-VET__, __ScienceQA__, __TextVQA__, and __GQA__. These results position attention steering as a simple, model-agnostic, and principled route to safer, more faithful multimodal generation.

![](readme_assets/figure_2.jpeg)


## Table of Contents
- [Env Setup](#env-setup)
- [Data Preparation](#data-preparation)
  - [POPE / MM-VET / MMMU / ScienceQA / TextVQA / GQA](#pope--mm-vet--mmmu--scienceqa--textvqa--gqa)
  - [CHAIR](#chair)
  - [MMHal-Bench](#mmhal-bench)
  - [Final Directory Layout Examples](#final-directory-layout-examples)
- [Get Started!](#get-started)
  - [Evaluation scripts](#evaluation-scripts)
  - [Text-centric head identification](#text-centric-head-identification)


## Env Setup

Two **separate environments** are required:
- **ascd**: for all models **except Qwen**  
- **ascd-qwen**: **Qwen** models only


#### 1) Non-Qwen (ascd)
```bash
conda create -n ascd python=3.10 -y && conda activate ascd
pip install -e ".[llava_series]"
```

#### 2) Qwen (ascd-qwen)
```bash
conda create -n ascd-qwen python=3.10 -y && conda activate ascd-qwen
pip install -e ".[qwen]"
```

## Data Preparation

### POPE / MM-VET / MMMU / ScienceQA / TextVQA / GQA
Follow this instructions for download:  
👉 https://tinyllava-factory.readthedocs.io/en/latest/Evaluation.html

### CHAIR
Follow the official repository to download and prepare:  
👉 https://github.com/Maxlinn/CHAIR-metric-standalone


### MMHal-Bench
Download from the official link:  
👉 https://huggingface.co/datasets/Shengcao1006/MMHal-Bench/tree/main

Place it under your data root (see data layout below).


### Final Directory Tree

> The expected minimal layout. You can choose any data root (here we use `data/`).

```
data/
├── chair/
│   ├── annotations/
│   │   ├── captions_train2014.json
│   │   ├── instances_train2014.json
│   │   ├── captions_val2014.json
│   │   └── instances_val2014.json
│   ├── answers/
│   └── val2014/
│
├── mmhal-bench/
│   ├── images/
│   ├── answers/
│   ├── response_template.json
│   └── results/
│
├── pope/           # check in the above link
├── mm-vet/         # check in the above link
├── mmmu/           # check in the above link
├── scienceqa/      # check in the above link
├── textvqa/        # check in the above link
└── gqa/            # check in the above link
```


## Get Started

### Evaluation scripts
All runnable scripts live under the folders **`experiments_*/scripts`**.

1. **Set your data root** by modifying `EVAL_DIR` to point to your dataset root (see the [Final Directory Tree](#final-directory-tree)).  

2. **Run a script**, e.g.,
   ```bash
   sh experiments_v3/scripts/pope-llava_series.sh
   ```

### Text-centric head identification
The list of text-centric head score maps is available [here](./text_centric_heads/). If you need to determine the text-centric head distribution, adjust paths/arguments as needed, then run **in order**:
```bash
sh experiments_v3/scripts/chair_attn.sh
sh experiments_v3/scripts/analyse_attn.sh
```



## Citation

If you find our code or models useful in your work, please cite [our paper](https://arxiv.org/abs/2506.14766):

```bibtex
@misc{wang2025ascdattentionsteerablecontrastivedecoding,
      title={ASCD: Attention-Steerable Contrastive Decoding for Reducing Hallucination in MLLM}, 
      author={Yujun Wang and Jinhe Bi and Yunpu Ma and Soeren Pirk},
      year={2025},
      eprint={2506.14766},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2506.14766}, 
}
```