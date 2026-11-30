# Multimodal AI | PyTorch reference experiment
An AI-assisted portfolio learning project, generated and executed by ChatGPT on 2026-11-30. It demonstrates a small, reproducible multimodal training pipeline; it is not evidence of independent professional large-language-model training. Personal reproduction and review are still needed.

## Objective
This reference experiment explores a basic form of multimodal fusion: answering a fixed color or shape question about an input image. The aim is to demonstrate the end-to-end engineering process on a manageable CPU-scale problem, from deterministic data generation to checkpoint selection and held-out evaluation. The task deliberately does not require a pretrained language model or GPU.

## Dataset
The data generator produces 32×32 RGB images containing a circle, square or triangle, rendered in one of four colors. Shape position, size and background are randomized. Each example is paired with one of two fixed question IDs. The target is the corresponding color or shape label. Training, validation and test sets use separate deterministic seed ranges, containing 1,600, 400 and 600 examples respectively. These are synthetic samples from the same generator, not an external benchmark or real-world photographs. The fixed question IDs are a deliberately simplified language representation.

## Architecture and training
The visual branch uses two convolutional layers, ReLU activations, pooling and a 64-dimensional image representation. A learnable embedding maps each of the two question IDs to a 16-dimensional representation. Concatenating both representations produces an 80-dimensional fused vector, which feeds a small classification head with seven output labels. The model contains 43,591 trainable parameters. AdamW with a learning rate of 0.002, batch size of 64, and cross-entropy loss was used for 14 epochs. The best validation-accuracy checkpoint was selected before the test evaluation (epoch 11).

## Results
The executed CPU run recorded 97.33% held-out accuracy (584 of 600), with 99.68% color and 94.77% shape accuracy. The validation accuracy reached 96.75%. As diagnostic input interventions, replacing the image with zeros reduced accuracy to 28.67%, while replacing every question ID with the color-question ID reduced accuracy to 52%. These interventions are not separately trained baselines and may introduce distribution shift. The reference run used PyTorch 2.10.0+cpu, seed 42, two CPU threads. The epoch history is available in the CSV.

## Limitations and next steps
The dataset is intentionally simple and the two question IDs are not free-form natural language. The experiment does not establish performance on real images, pretrained VLMs, large-scale distributed training, or production workloads. The next meaningful extension is a real image-text dataset with a pretrained vision-language model and parameter-efficient fine-tuning, then evaluation of generalization, GPU memory usage, mixed precision and training efficiency. Such work is proposed, not completed. A human portfolio owner should personally reproduce the experiment and document their own changes and learning before citing it as their experience.

## Reproduce
```bash
cd multimodal-ai
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py --epochs 14 --out reproduced
```
The script generates the checkpoint, metrics, training log and example predictions. The original binary checkpoint is in the local application ZIP, not uploaded here. No 100-hour engagement has been performed.

[Training code](train.py) · [Recorded epoch metrics](training_log.csv)

## Further evidence

- [Verified reproduction and fresh checkpoint](REPRODUCTION.md)
- [Pretrained SmolVLM LoRA experiment (execution pending)](PRETRAINED_VLM.md)
