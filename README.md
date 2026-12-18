<div align="center">

<img src="assets/safire.png" alt="SAFIRE" width="110">

<h1>SAFIRE</h1>

<h3>Safety-Critical Benchmark for Fine-grained Fire and Smoke Understanding in Multimodal LLMs</h3>

<p>
  <img src="https://img.shields.io/badge/Venue-EMNLP%202026%20Findings-4B5FC1?style=flat-square" alt="Venue: EMNLP 2026 Findings">
  <a href="https://arxiv.org/abs/2609.07823"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="Paper: arXiv"></a>
  <a href="https://risys-lab.github.io/SAFIRE"><img src="https://img.shields.io/badge/Project-Page-2E8B57?style=flat-square&logo=googlechrome&logoColor=white" alt="Project: Page"></a>
  <a href="https://huggingface.co/collections/RISys-Lab/safire-datasets-benchmarks-and-model"><img src="https://img.shields.io/badge/Datasets-Hugging%20Face-E08A00?style=flat-square&logo=huggingface&logoColor=white" alt="Datasets: Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-6E7781?style=flat-square" alt="License: Apache 2.0"></a>
</p>

<p><img src="assets/divider.svg" alt="" width="100%" height="3"></p>

<p>Pengfei Li<sup>1</sup>, Naufal Suryanto<sup>1</sup>, Sicheng Zhang<sup>1</sup>, Mohammad Alsharid<sup>1</sup>, Muzammal Naseer<sup>1,2</sup></p>

<p><sub><sup>1</sup> Khalifa University &nbsp; <sup>2</sup> University of Western Australia</sub></p>

<p>
  <a href="#-news">News</a> &nbsp;•&nbsp;
  <a href="#-overview">Overview</a> &nbsp;•&nbsp;
  <a href="#-data">Data</a> &nbsp;•&nbsp;
  <a href="#-getting-started">Getting&nbsp;Started</a> &nbsp;•&nbsp;
  <a href="#-evaluation">Evaluation</a> &nbsp;•&nbsp;
  <a href="#-citation">Citation</a> &nbsp;•&nbsp;
  <a href="#-license">License</a>
</p>

<p><img src="assets/divider.svg" alt="" width="100%" height="3"></p>

</div>

## 📰 News

- **2026-09-07:** The SAFIRE paper is available on [arXiv](https://arxiv.org/abs/2609.07823).
- **2026-08-31:** The SAFIRE [datasets](#-data) are on Hugging Face.
- **2026-08-21:** SAFIRE is accepted to EMNLP 2026 as Findings, and the [project page](https://risys-lab.github.io/SAFIRE/) is online.

## 🔍 Overview

SAFIRE tests whether multimodal LLMs understand fire and smoke in context: a house fire is dangerous, a campfire is not, and steam or haze is not smoke.

It has **83K images** from **20 real-world scenarios** and **193K multiple-choice questions** covering **10 reasoning dimensions**, from counting and attributes to intention and human presence.

<p align="center">
  <img src="assets/safire_windmill.png" alt="SAFIRE overview: scenarios and reasoning dimensions" width="50%">
</p>

### Start Here

| I want to… | Go to |
| --- | --- |
| Evaluate a multimodal LLM | [Quick evaluation](#quick-evaluation) |
| See all evaluation options and the output format | [Evaluation guide](docs/evaluation.md) |
| Download the data | [Data](#-data) |

## 📂 Data

| Dataset | Contents | Split |
| --- | --- | --- |
| [SAFIRE_193K_mcvqa](https://huggingface.co/datasets/RISys-Lab/SAFIRE_193K_mcvqa) | 193K multiple-choice questions | `test` |
| [SAFIRE_83K](https://huggingface.co/datasets/RISys-Lab/SAFIRE_83K) | 83K images with captions and scenario labels | `train` |

The 20 scenarios fall into five groups:

| Group | Scenarios |
| --- | --- |
| Natural phenomena | Grassland, volcano, forest, meteor |
| Industrial operations | Aerospace assets, flare stack, metal forging |
| Accidents | Residential fire, explosion, vehicle fire |
| Recreation | Firework, sky lantern, barbecue, campfire, torch |
| Controlled everyday fires | Waste disposal, gas stove, incense burning, candle, smoking |

## 🚀 Getting Started

```bash
git clone https://github.com/RISys-Lab/SAFIRE.git
cd SAFIRE
conda create -n safire python=3.10
conda activate safire
pip install -r requirements.txt
```

SAFIRE uses vLLM for inference. Some GPUs need extra steps, described in the [vLLM documentation](https://docs.vllm.ai/en/latest/).

## 🧪 Evaluation

### Quick Evaluation

The script downloads the data and scores the model:

```bash
python -m safire.evaluate_mllm --model Qwen/Qwen2.5-VL-7B-Instruct --output_dir ./outputs
```

See the [evaluation guide](docs/evaluation.md) for multi-GPU options, the output format and CLIP-style encoders.

## 📝 Citation

If you find SAFIRE useful in your research, please consider citing our paper:
```bibtex
@inproceedings{li2026safire,
  title={SAFIRE: Safety-Critical Benchmark for Fine-grained Fire and Smoke Understanding in Multimodal LLMs},
  author={Li, Pengfei and Suryanto, Naufal and Zhang, Sicheng and Alsharid, Mohammad and Naseer, Muzammal},
  booktitle={The 2026 Conference on Empirical Methods in Natural Language Processing},
  year={2026}
}
```

## 📜 License

The code in this repository is licensed under the [Apache License 2.0](LICENSE). Datasets hosted on Hugging Face are covered by the terms on their own pages.

---

<p align="center">
  <a href="https://github.com/RISys-Lab"><img src="https://github.com/RISys-Lab.png?size=200" alt="RISys-Lab" width="40"></a><br>
  <sub>Developed at <a href="https://github.com/RISys-Lab"><b>Robust Intelligent Systems Lab (RISys-Lab)</b></a>, Khalifa University</sub>
</p>
