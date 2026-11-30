# Pretrained VLM fine-tuning: SmolVLM + LoRA

**Status: implementation prepared; not yet executed in the current environment.** No pretrained-model training metrics or weights are claimed here until the run completes.

[Open GPU notebook in Colab](https://colab.research.google.com/github/Praxxn/engineering-portfolio/blob/main/multimodal-ai/finetune_colab.ipynb)

Model: [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct). Dataset: [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA). This is a real image-and-text generative model. The small experiment freezes base weights and trains rank-8 LoRA adapters on language attention projections. It masks prompt tokens, evaluates on a separate test split before and after training, and saves the adapter and actual metrics. ChartQA may be familiar to the pretrained model; this is a smoke test, not a novel benchmark.

Run in Colab or another internet-enabled Python environment with PyTorch installed:
```bash
pip install -r vlm-requirements.txt
python finetune_smolvlm.py --train 64 --test 24 --epochs 1 --out vlm-results
```
Review the metrics and predictions before publishing the result. Do not represent AI-generated code or this smoke test as prior professional experience.
