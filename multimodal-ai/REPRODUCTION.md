# Independently reproduce the synthetic PyTorch experiment

ChatGPT reran the original script on 2026-11-30 using PyTorch 2.10.0+cpu. Every tensor in the best checkpoint exactly matched the first run. Test accuracy: 584/600 (97.33%). Best validation accuracy: 96.75% at epoch 11. Actual elapsed training/evaluation time: 6.2 seconds. No human 100-hour time log exists.

[Reproduced checkpoint on Google Drive (owner must enable link viewing)](https://drive.google.com/file/d/1JyRfDkuKVy4TY7HcoJqxI8kE1crYyjlC/view?usp=drivesdk)

Checkpoint SHA-256: `f595a0ffc4005539d17987b7decbe80c88027e100de7d3b57a063e8318518ef9`.

## Learn the model by running it
```bash
git clone https://github.com/Praxxn/engineering-portfolio.git
cd engineering-portfolio/multimodal-ai
pip install -r requirements.txt
python train.py --epochs 14 --out reproduced
```

- Inspect Shapes.__getitem__: an image tensor, question ID and class label form each sample.
- Inspect VQA.forward: concatenate image features and the question embedding; predict seven classes.
- Explain the difference between validation (choosing checkpoint) and test (final evaluation).
- Inspect no_image and no_question metrics; interventions show dependence on both inputs, not separately trained baselines.
- Change seed or learning rate and record the actual results, including failures.
- Explain why a tiny classifier with two question IDs is not a language model.
