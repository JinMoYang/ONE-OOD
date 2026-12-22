"""Extract penultimate features, logits and the classifier head of a frozen checkpoint (the input of evaluate.py).

    python extract_features.py --source torchvision --model resnet50:IMAGENET1K_V1 --id imagenet \
        --id_train DATA/ILSVRC12/train --id_test DATA/ILSVRC12/val --id_test_list imagenet_test_images.txt \
        --ood ssb_hard=DATA/ssb_hard ninco=DATA/ninco ... --out features/imagenet_resnet50

The feature is taken at the input of the final linear layer, so logits = W z + b holds exactly. Preprocessing and
sampling follow the paper:
  * ImageNet images are resized to 224 x 224 (the three larger models: their own input size, set with --size) and
    normalized with the mean and standard deviation of the checkpoint's configuration (timm pretrained_cfg; the ImageNet
    statistics for torchvision and Hugging Face checkpoints). CIFAR images are resized to 32 x 32 and normalized with
    the dataset statistics.
  * The ID training split is stored in a fixed random order (seed 3).
  * The ImageNet ID test set is the list of 10,000 validation images in imagenet_test_images.txt.
  * Each OOD set contributes min(10,000, size) distinct images, chosen by a random permutation (seed 3).
"""
import argparse, os
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

NORM = {"imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))}
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class ImageDir(Dataset):
    """Every image below a directory, in sorted order, with label -1 (OOD sets have no ID labels)."""

    def __init__(self, root, transform):
        self.files = sorted(os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.lower().endswith(IMAGE_EXT))
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.transform(Image.open(self.files[i]).convert("RGB")), -1


def load_model(source, name, num_classes, checkpoint=None):
    if source == "timm":
        import timm
        model = timm.create_model(name, pretrained=True)
    elif source == "torchvision":
        import torchvision
        arch, weights = name.split(":")
        model = getattr(torchvision.models, arch)(weights=weights)
    elif source == "huggingface":
        from transformers import AutoModelForImageClassification
        model = AutoModelForImageClassification.from_pretrained(name)
    elif source == "openood":
        from models_cifar import ResNet18_32x32
        model = ResNet18_32x32(num_classes)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    elif source == "robustbench":
        from robustbench.utils import load_model as robustbench_model
        model = robustbench_model(name, dataset=f"cifar{num_classes}", threat_model="corruptions")
    else:
        raise ValueError(f"unknown source {source}")
    head = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    assert head.out_features == num_classes, head
    return model.eval(), head


@torch.no_grad()
def extract(model, head, dataset, device, batch_size, workers):
    captured = {}
    hook = head.register_forward_hook(lambda m, inp, out: captured.update(z=inp[0], logits=out))
    zs, ls, ys = [], [], []
    for x, y in DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=True):
        model(x.to(device))
        zs.append(captured["z"].flatten(1).float().cpu())
        ls.append(captured["logits"].flatten(1).float().cpu())
        ys.append(torch.as_tensor(y))
    hook.remove()
    return {"features": torch.cat(zs), "logits": torch.cat(ls), "labels": torch.cat(ys)}


def build_transform(source, model, dataset, size=None):
    """Resize to size x size and normalize. timm ImageNet checkpoints use the mean and std of their own configuration
    (0.5 for the ViT-B/16 augreg and SAM checkpoints); the other ImageNet checkpoints use the ImageNet statistics."""
    size = size or (224 if dataset == "imagenet" else 32)
    mean, std = NORM[dataset]
    if source == "timm" and dataset == "imagenet":
        mean, std = tuple(model.pretrained_cfg["mean"]), tuple(model.pretrained_cfg["std"])
    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(mean, std)])


def permuted(dataset, limit=None, seed=3):
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))
    return Subset(dataset, order[:limit].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["timm", "torchvision", "huggingface", "openood", "robustbench"])
    ap.add_argument("--model", required=True, help="identifier as listed in checkpoints.py")
    ap.add_argument("--checkpoint", default=None, help="state dict, only for --source openood")
    ap.add_argument("--id", required=True, choices=["cifar10", "cifar100", "imagenet"])
    ap.add_argument("--id_train", required=True, help="ImageFolder root of the ID training split")
    ap.add_argument("--id_test", required=True, help="ImageFolder root of the ID test split")
    ap.add_argument("--id_test_list", default=None, help="restrict the test split to these files (relative to --id_test)")
    ap.add_argument("--ood", nargs="*", default=[], help="name=directory pairs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_ood", type=int, default=10000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--size", type=int, default=None,
                    help="input resolution; default 224 (ImageNet) or 32 (CIFAR); the larger models use the size in checkpoints.LARGE")
    args = ap.parse_args()

    num_classes = {"cifar10": 10, "cifar100": 100, "imagenet": 1000}[args.id]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, head = load_model(args.source, args.model, num_classes, args.checkpoint)
    transform = build_transform(args.source, model, args.id, args.size)
    model.to(device)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"weight": head.weight.detach().cpu(), "bias": head.bias.detach().cpu()}, os.path.join(args.out, "head.pt"))

    splits = {"train": permuted(datasets.ImageFolder(args.id_train, transform))}
    test = datasets.ImageFolder(args.id_test, transform)
    if args.id_test_list:
        index = {os.path.relpath(path, args.id_test): i for i, (path, _) in enumerate(test.samples)}
        with open(args.id_test_list) as f:
            test = Subset(test, [index[line.strip()] for line in f if line.strip()])
    splits["test"] = test
    for pair in args.ood:
        name, root = pair.split("=", 1)
        splits[name] = permuted(ImageDir(root, transform), args.max_ood)

    for name, dataset in splits.items():
        path = os.path.join(args.out, f"{name}.pt")
        if os.path.exists(path):
            print(f"{name}: {path} exists, skipped")
            continue
        out = extract(model, head, dataset, device, args.batch_size, args.workers)
        torch.save(out, path)
        print(f"{name}: {len(out['labels'])} samples, feature dim {out['features'].shape[1]}")


if __name__ == "__main__":
    main()
