# MHNG with Transformer-Decoder LangCoder

Emergent communication between two artificial agents via the **Metropolis-Hastings Naming
Game (MHNG)**, using a **Transformer-decoder-based language coder** (a cross-attention
message encoder/decoder) to turn each agent's visual latent representation into a discrete,
communicable message.

This repository accompanies:

> Nguyen Le Hoang, Yuta Matsui, Akira Taniguchi, and Tadahiro Taniguchi,
> "Compositional Generalization in Emergent Communication via Metropolis–Hastings Naming
> Game With Transformer Language Models," *IEEE Transactions on Cognitive and Developmental
> Systems*, 2026. DOI: [10.1109/TCDS.2026.3699989](https://doi.org/10.1109/TCDS.2026.3699989)

which builds on the original MHNG framework:

> Tadahiro Taniguchi, Yuto Yoshida, Yuta Matsui, Nguyen Le Hoang, Akira Taniguchi, and
> Yoshinobu Hagiwara, "Emergent communication through Metropolis-Hastings naming game with
> deep generative models," *Advanced Robotics*, 37:19, 1266-1282, 2023.
> DOI: [10.1080/01691864.2023.2260856](https://doi.org/10.1080/01691864.2023.2260856)

Paper PDFs aren't included in this repository; use the DOI links above.

## How it works

Two agents each have their own perception encoder/decoder and their own language coder.
Repeatedly, one agent (the speaker) encodes an image into a discrete message and sends it
to the other agent (the listener). The listener treats "adopt the speaker's message" and
"keep decoding its own message" as two competing hypotheses about its own latent, and
accepts the speaker's message with a Metropolis-Hastings acceptance probability computed
from a likelihood ratio between the two decodes. Over many rounds and both directions, the
two agents converge on a shared, informative vocabulary without ever backpropagating
through a single joint objective.

The language coder (`langCoder.py`) is Transformer-decoder-based: a latent vector is
projected into a handful of "memory" tokens, and a stack of learned message queries
cross-attends over that memory (via `nn.TransformerDecoder`) to produce message logits;
a second, independently-weighted decoder stack reconstructs a latent from a received
message the same way.

See the docstrings in `MHNG.py` and `langCoder.py` for the full algorithmic detail.

## Repository layout

```
main.py              Entry point: build a model, train it, then evaluate it
MHNG.py               The MHNG model + training loop (the core algorithm)
langCoder.py          Transformer-decoder-based message encoder/decoder
config.py             Per-dataset hyperparameters + dataloader construction
base/
  base_model.py       Perception encoders/decoders (backbones selectable by name)
  cifar_resnet.py     ResNet variant adapted for small (e.g. CIFAR) images
  dataloader.py       Dataset wrappers (MNIST/FashionMNIST/KMNIST, CIFAR-10/100,
                      ImageNet-100, COCO)
  evaluation.py       Post-training linear-probe evaluation utilities
  utils.py            Logging, plotting, and loss-function helpers
eval/                 Ad-hoc analysis/visualization scripts (drafts, not part of the
                      main pipeline)
```

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ and a CUDA-capable GPU (training uses `torch.amp` mixed precision
and assumes `device_type='cuda'`).

## Data

Before running, update the dataset root path in `config.py`:

```python
path = '/home/nlhoang/MachineLearning/data/'  # change this to your own dataset root
```

Torchvision-provided datasets (MNIST, FashionMNIST, KMNIST, CIFAR-10/100) are downloaded
automatically the first time they're used. ImageNet-100 is loaded via the HuggingFace
`datasets` library (`clane9/imagenet-100`). COCO requires a local `COCO/` folder (with
`train2017/`, `val2017/`, and `annotations/`) under the dataset root -- see
`base/dataloader.py`'s `GenericCOCODataset` docstring.

## Usage

```bash
python main.py --dataset CIFAR
```

This will:
1. build two agents (encoder + decoder + Transformer-decoder langCoder each),
2. train them with the MHNG naming game for the dataset's configured number of epochs
   (see `config.py`'s `configurations()`),
3. run a post-training linear-probe evaluation of how well each agent's emergent messages
   predict the ground-truth class label.

Useful flags (see `main.py`'s `args_define()` for the full list):

| Flag | Description |
|---|---|
| `--dataset` | `MNIST`, `FashionMNIST`, `CIFAR`, `CIFAR100`, `ImageNet100`, or `COCO` |
| `--seed` | random seed (`-1` picks and prints a random one) |
| `--debug` | run a short 2-epoch smoke test instead of a full training run |
| `--num-workers` | dataloader worker processes |
| `--run-path` | where to save checkpoints/logs (auto-generated under `experiments/` if unset) |

Each run creates a timestamped directory under `experiments/` containing the training log
(`run.log`), periodic model checkpoints, and loss/acceptance-rate plots.

