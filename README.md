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

- **2026-08-21:** SAFIRE is accepted to EMNLP 2026 as Findings! Project page is now live.

## 🔍 Overview

**SAFIRE** (**S**afety-**A**ware **Fi**re-smoke **R**easoning **E**valuation) is the first large-scale benchmark designed to evaluate Multimodal Large Language Models (MLLMs) in safety-critical fire and smoke scenarios.

### Why Context Matters
> **Current benchmarks often fail to distinguish between critical fires (e.g., Residential scenario fires) and benign ones (e.g., campfires), or misinterpret water vapor, haze, cloud as smoke. SAFIRE is designed to test models' specific context-aware reasoning capabilities on fire and smoke.**

<p align="center">
  <img src="assets/safire_windmill.png" alt="SAFIRE Overview" width="50%">
</p>

SAFIRE addresses this by providing:

* **83K** high-quality images across **20 real-world scenarios**.
* **193K** Multiple-Choice VQA (MCVQA) pairs.
* **10 Reasoning Dimensions**:

| | |
| :--- | :--- |
| 🔢 **Target Counting** | 🏷️ **Classification** |
| 🧠 **General Reasoning** | 🔥 **Fire/Smoke Intention** |
| 😨 **Emotional Response** | 📖 **Linguistic Polysemy** |
| 👁️ **Fire/smoke Attributes** | 📐 **Spatial Correlation** |
| 📍 **Position Identification** | 🚫 **Human Presence** |

## 📂 Data

### Dataset Statistics

The dataset is categorized into **5 Groups** and **20 Scenarios**:

| Group | Scenarios |
| :--- | :--- |
| 🌿 **Natural Phenomena** | Grassland, Volcano, Forest, Meteor |
| 🏭 **Industrial Operations** | Aerospace assets, Flare stack, Metal forging  |
| ⚠️ **Accident Incidents** | Residential fire, Explosion, Vehicle fire|
| 🎆 **Recreational Activities** | Firework, SkyLantern, Barbecue, Campfire, Torch |
| 🕯️ **Civil Controlled Scenes** | Waste disposal, Gas stove, Incense burning, Candle, Smoking |

### Available Datasets

The SAFIRE benchmark consists of multiple datasets hosted on Hugging Face. The evaluation script automatically downloads the requested subset/split.

  - **[RISys-Lab/SAFIRE_193K_mcvqa](https://huggingface.co/datasets/RISys-Lab/SAFIRE_193K_mcvqa)** (193K Multiple Choice QA)
    - **Subset**: `mcqa`
    - **Split**: `test`

  - **[RISys-Lab/SAFIRE_83K](https://huggingface.co/datasets/RISys-Lab/SAFIRE_83K)** (83K Images with Captions and Scenario
  Categories)
    - **Subset**: `data`
    - **Split**: `train`

<!-- > More datasets will be added soon. -->

## 🚀 Getting Started

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/RISys-Lab/SAFIRE.git
    cd SAFIRE
    ```

2.  **Create a virtual environment:**
    ```bash
    conda create -n safire python=3.10
    conda activate safire
    ```

3.  **Install dependencies:**
    We utilize `vLLM` for efficient MLLM inference.
    ```bash
    pip install -r requirements.txt
    ```

    > [!NOTE]
    > Different hardware configurations may require specific vLLM installation steps or arguments. Please refer to the [official vLLM documentation](https://docs.vllm.ai/en/latest/) for detailed instructions tailored to your hardware.

## 🧪 Evaluation

### MLLM Evaluation

To evaluate MLLMs on SAFIRE, use the `safire/evaluate_mllm.py` script. You can run it as a module:
```bash
python -m safire.evaluate_mllm --model <model_name> --batch_size <batch_size> --output_dir <output_dir>
```

- `model_name`: The name of the MLLM to evaluate. This should be a Hugging Face model name that can be loaded using vLLM (e.g., `Qwen/Qwen2.5-VL-7B-Instruct`).
- `batch_size`: The batch size to use for inference (default: `128`).
- `output_dir`: The directory to save the output JSONL file (default: `./outputs`).
- **Note**: The `safire.evaluate_mllm` script supports **all parameters** provided by `vLLM`. You can pass any `vLLM` configuration arguments (e.g., `--tensor-parallel-size`, `--gpu-memory-utilization`) directly.

> If the model cannot fit on a single GPU, please use `--tensor-parallel-size` to specify the tensor parallelism (see [vLLM documentation](https://docs.vllm.ai/en/latest/) for more details).

<details>
<summary><b>Evaluation Output Format</b> (Click to expand)</summary>

The evaluation script generates a JSON file named `<model_name>_<timestamp>-results.json` in the specified `output_dir`. This file allows for in-depth analysis of model performance.

**Example Output:**

```json
{
    "model": "Qwen/Qwen2.5-VL-7B-Instruct",
    "timestamp": "20251212_153000",
    "overall_accuracy": 58.6,
    "total_samples": 224000,
    "scenario_accuracy": {
        "House Fire": {
            "accuracy": 61.7,
            "correct": ...,
            "count": ...
        },
        ...
    }
}
```

This output structure facilitates tracking performance metrics across different models and specific scenarios.
</details>

### Vision-Language Encoder Evaluation
<!-- > Fine-tuned domain specific [FireCLIP](https://huggingface.co/fesvhtr/FireCLIP-ViT-L14-336) can be found in our Hugging Face repo. -->

To conduct scenario-wise `zero-shot` inference, use `safire/evaluate_mme_zero.py`.
```bash
python safire/evaluate_mme_zero.py --model <model_name> --output "./result.xlsx" --dataset "RISys-Lab/SAFIRE_IMG" --data_dir "safire_11K" --split "train" 
```

To conduct scenario-wise `few-shot` inference, use `safire/evaluate_mme_few.py`. 
```bash
python safire/evaluate_mme_few.py --model <model_name> --output "./result.xlsx" --few_shot_percent 0.03 --min_train_per_class 5 --min_images_per_class 10 --dataset "RISys-Lab/SAFIRE_IMG" --data_dir "safire_11K" --split "train"
```
  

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
