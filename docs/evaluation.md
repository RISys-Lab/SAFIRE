# Evaluation

Install the requirements in the [README](../README.md#-getting-started) first.

## MLLM Evaluation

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

## Vision-Language Encoder Evaluation

> [!NOTE]
> These scripts load `RISys-Lab/SAFIRE_IMG`, which is not public yet.

To conduct scenario-wise `zero-shot` inference, use `safire/evaluate_mme_zero.py`.
```bash
python safire/evaluate_mme_zero.py --model <model_name> --output "./result.xlsx" --dataset "RISys-Lab/SAFIRE_IMG" --data_dir "safire_11K" --split "train" 
```

To conduct scenario-wise `few-shot` inference, use `safire/evaluate_mme_few.py`. 
```bash
python safire/evaluate_mme_few.py --model <model_name> --output "./result.xlsx" --few_shot_percent 0.03 --min_train_per_class 5 --min_images_per_class 10 --dataset "RISys-Lab/SAFIRE_IMG" --data_dir "safire_11K" --split "train"
```
