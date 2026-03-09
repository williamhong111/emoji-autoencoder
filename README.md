# Emoji Autoencoder

Convolutional autoencoder trained on emoji images, with latent space vector arithmetic for attribute transfer.

Built for MSAI-437 (Winter 2026).

## What This Does

1. **Trains an autoencoder** on emoji face images (64×64) from the [Huggingface emoji dataset](https://huggingface.co/datasets/valhalla/emoji-dataset)
2. **Generates new emojis** by doing vector arithmetic in latent space (e.g. adding sunglasses to a face)

## Architecture

- **Encoder**: 4 conv layers (3→32→64→128→256) with BatchNorm + LeakyReLU, then FC to 128-dim latent vector
- **Decoder**: FC from 128-dim, then 4 transposed conv layers back to 64×64×3 with Sigmoid output
- **Loss**: MSE
- **Optimizer**: Adam with ReduceLROnPlateau scheduler

## Results

- ~180 face emojis filtered, augmented to 600/200/200 (train/val/test)
- Test MSE: ~0.018
- Vector arithmetic: Sunglasses Face − Smiling Face + Target Face = Generated composite

## How to Run

```bash
pip install torch torchvision datasets tqdm matplotlib pillow
jupyter notebook homework2.ipynb
```

Run all cells top to bottom. Takes about 15 min on CPU.

## Files

- `homework2.ipynb` — Full notebook with code, results, and discussion
- `autoencoder_weights.pth` — Saved model weights (generated after training)
- `latent_representations.npy` — Saved latent vectors (generated after training)

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- datasets (Huggingface)
- matplotlib
- Pillow
- tqdm
