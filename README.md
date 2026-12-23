# ONE: One Score for All

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://openreview.net/forum?id=TdowtEYAl1)
[![arXiv](https://img.shields.io/badge/arXiv-2612.36340-b31b1b.svg)](https://arxiv.org/abs/2612.36340)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.1-ee4c2c.svg)](https://pytorch.org)

Official code for **One Score for All: Robust OOD Detection across Pretrained Classifiers** (ICLR 2027,
[arXiv:2612.36340](https://arxiv.org/abs/2612.36340)).

Jin Mo Yang, Wooseok Lee, Hyung-Sin Kim, Saewoong Bahk

ONE is a post-hoc out-of-distribution (OOD) detection score. It is computed from a frozen classifier's penultimate
features and logits and a labeled in-distribution (ID) calibration set; the network is not updated. For each class, the
logit is penalized by the distance of the normalized feature to that class's center before pooling over classes:

```
S(z) = logsumexp_c( kappa_l * l_c(z) - kappa_m * (x - mu_c)^T P (x - mu_c) ),   x = z / ||z||
```

The class centers are sample means shrunk toward priors derived from the classifier weights, the shared covariance is
regularized according to the number of available samples, and the two evidence scales are fitted on the ID labels.
In the paper, on nine benchmark settings and 30 public ImageNet checkpoints, ONE has the smallest maximum regret among
the 25 evaluated scores (4.4 and 6.7 AUROC points) and the highest mean AUROC (86.9 and 85.6).

## Quick start

```python
from method import ONE
scorer = ONE().fit(train_features, train_logits, train_labels, W, b)
scores = scorer.score(features, logits)          # larger = more ID-like
```

`train_features` (N, D) are the penultimate features (the input of the final linear layer) of the labeled ID calibration
set, `train_logits` (N, C) and `train_labels` (N,) the corresponding logits and labels, and `W` (C, D) and `b` (C,) the
weight and bias of the final linear layer, so that `logits = features @ W.T + b`. To reproduce the paper's evaluation,
see [Reproducing the paper](#reproducing-the-paper).

## Files

| File | Content |
|---|---|
| `method.py` | ONE: class centers shrunk toward classifier-derived priors, sample-dependent covariance regularization, evidence scales fitted on ID labels, and class-wise combination before pooling (Section 4 of the paper). |
| `baselines.py` | Reference scores as in their papers: MSP, MaxLogit, Energy, GEN, KNN, Mahalanobis (MDS) and Mahalanobis++ (MDS++). |
| `metrics.py` | AUROC and FPR at 95% TPR (ID is the positive class). |
| `extract_features.py` | Extracts penultimate features, logits, and the classifier head of a checkpoint. |
| `evaluate.py` | Fits all scores on the ID training split and reports AUROC / FPR95 per OOD set and averaged over near-, far-, and all OOD sets. |
| `checkpoints.py` | The 9 benchmark checkpoints, the 30 public ImageNet checkpoints (grouped by training recipe), the three larger models, and the OOD sets. |
| `models_cifar.py` | ResNet-18 for 32x32 inputs (architecture of the OpenOOD v1.5 CIFAR checkpoints). |
| `imagenet_test_images.txt` | The 10,000 ImageNet validation images used as the ID test set. |

## Setup

```bash
pip install -r requirements.txt
```

The public ImageNet checkpoints are downloaded by timm, torchvision, and Hugging Face on first use. The CIFAR ResNet-18
checkpoints and the datasets are from [OpenOOD v1.5](https://github.com/Jingkang50/OpenOOD), and the WRN-40-2 from
[RobustBench](https://github.com/RobustBench/robustbench).

Datasets follow the OpenOOD v1.5 benchmark organization (image folders). The ID training and test splits are read as
ImageFolder directories; each OOD set is a directory of images.

## Reproducing the paper

**1. Extract features** for one checkpoint (identifiers are listed in `checkpoints.py`):

```bash
python extract_features.py --source torchvision --model resnet50:IMAGENET1K_V1 --id imagenet \
    --id_train DATA/ILSVRC12/train --id_test DATA/ILSVRC12/val --id_test_list imagenet_test_images.txt \
    --ood ssb_hard=DATA/ssb_hard ninco=DATA/ninco imagenet_o=DATA/imagenet_o places=DATA/places \
          sun=DATA/sun inaturalist=DATA/inaturalist textures=DATA/textures openimage_o=DATA/openimage_o \
    --out features/imagenet_resnet50
```

For CIFAR checkpoints use `--id cifar10` or `--id cifar100`, `--source openood --checkpoint <state dict>` or
`--source robustbench --model Hendrycks2020AugMix_WRN`, and the CIFAR OOD sets listed in `checkpoints.py`.

**2. Evaluate:**

```bash
python evaluate.py --features features/imagenet_resnet50
```

## Protocol details

* Inputs: ImageNet images are resized to 224 x 224 and normalized with the mean and standard deviation of each
  checkpoint's configuration (timm `pretrained_cfg`; the ImageNet statistics for torchvision and Hugging Face
  checkpoints); the three larger models use their own input size (`checkpoints.LARGE`, `--size`). CIFAR inputs are
  32 x 32 and normalized with the CIFAR-10 or CIFAR-100 statistics. The penultimate feature is the input of the final linear
  layer, so the logits are exactly `W z + b`.
* Calibration uses the whole ID training split, stored in a fixed random order (seed 3).
* OOD sets: each set contributes min(10,000, size) distinct images, selected by a seeded random permutation.
* The two scales of ONE are fitted on at most 100,000 calibration samples (a random subset for larger sets).
* Baselines follow the original papers: MDS and MDS++ use class means and one empirical covariance from all training
  features (pseudoinverse, no shrinkage); KNN uses k = 50 on unit features with a bank of at most 200,000 features;
  GEN uses gamma = 0.1 and the top min(100, C) probabilities.

## Citation

```bibtex
@inproceedings{yang2027one,
  title     = {One Score for All: Robust {OOD} Detection across Pretrained Classifiers},
  author    = {Yang, Jin Mo and Lee, Wooseok and Kim, Hyung-Sin and Bahk, Saewoong},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  eprint    = {2612.36340},
  archivePrefix = {arXiv}
}
```

## License

MIT. See [LICENSE](LICENSE).
