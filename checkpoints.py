"""Checkpoints and OOD sets used in the paper. All checkpoints are public; they are used as released.

Each entry is (source, identifier):
  timm         timm.create_model(identifier, pretrained=True)
  torchvision  torchvision.models.<name>(weights=<enum>), written "name:WEIGHTS"
  huggingface  transformers.AutoModelForImageClassification.from_pretrained(identifier)
  openood      OpenOOD v1.5 benchmark checkpoint (ResNet-18 for 32x32 inputs), loaded with models_cifar.ResNet18_32x32
  robustbench  robustbench.utils.load_model(identifier, dataset="cifar100", threat_model="corruptions")
"""

CIFAR_FAR = ["svhn", "places365", "lsun", "isun", "textures", "mnist"]
OOD_SETS = {   # keyed by the ID dataset; eight OOD sets each, following the OpenOOD v1.5 organization
    "cifar10": {"near": ["cifar100", "tiny_imagenet"], "far": CIFAR_FAR},
    "cifar100": {"near": ["cifar10", "tiny_imagenet"], "far": CIFAR_FAR},
    "imagenet": {"near": ["ssb_hard", "ninco", "imagenet_o"], "far": ["places", "sun", "inaturalist", "textures", "openimage_o"]},
}

# Nine benchmark settings (Table 2, left).
BENCHMARK = {
    "cifar10_resnet18":   ("openood", "cifar10_res18_v1.5"),
    "cifar100_resnet18":  ("openood", "cifar100_res18_v1.5"),
    "cifar100_wrn40_2":   ("robustbench", "Hendrycks2020AugMix_WRN"),
    "imagenet_resnet50":  ("torchvision", "resnet50:IMAGENET1K_V1"),
    "imagenet_vit_b16":   ("timm", "vit_base_patch16_224.augreg2_in21k_ft_in1k"),
    "imagenet_swin_b":    ("huggingface", "microsoft/swin-base-patch4-window7-224"),
    "imagenet_convnext_b": ("timm", "convnext_base.fb_in1k"),
    "imagenet_deit_b":    ("timm", "deit_base_patch16_224.fb_in1k"),
    "imagenet_effnet_b0": ("timm", "efficientnet_b0.ra_in1k"),
}

# Thirty public ImageNet checkpoints (Table 2, right), grouped by training recipe as in the paper.
PANEL = {
    "CE": [  # torchvision V1 CNNs trained with one-hot cross-entropy
        ("torchvision", "resnet50:IMAGENET1K_V1"), ("torchvision", "resnet152:IMAGENET1K_V1"),
        ("torchvision", "resnext101_32x8d:IMAGENET1K_V1"), ("torchvision", "wide_resnet101_2:IMAGENET1K_V1"),
        ("torchvision", "regnet_y_16gf:IMAGENET1K_V1"), ("torchvision", "mobilenet_v2:IMAGENET1K_V1"),
        ("torchvision", "mobilenet_v3_large:IMAGENET1K_V1")],
    "Other": [  # their V2 versions and four other ResNet-50 recipes
        ("timm", "resnet50.bt_in1k"), ("timm", "resnet50.gluon_in1k"), ("timm", "resnet50.am_in1k"), ("timm", "resnet50.ram_in1k"),
        ("torchvision", "resnet50:IMAGENET1K_V2"), ("torchvision", "resnet152:IMAGENET1K_V2"),
        ("torchvision", "resnext101_32x8d:IMAGENET1K_V2"), ("torchvision", "wide_resnet101_2:IMAGENET1K_V2"),
        ("torchvision", "regnet_y_16gf:IMAGENET1K_V2"), ("torchvision", "mobilenet_v2:IMAGENET1K_V2"),
        ("torchvision", "mobilenet_v3_large:IMAGENET1K_V2")],
    "BCE": [  # ResNet-50 trained with per-class binary cross-entropy
        ("timm", "resnet50.a3_in1k"), ("timm", "resnet50.a1_in1k"), ("timm", "resnet50.a1h_in1k"), ("timm", "resnet50_gn.a1h_in1k")],
    "Trf.": [  # transformers and ConvNeXt
        ("timm", "vit_base_patch16_224.augreg_in1k"), ("timm", "vit_base_patch16_224.sam_in1k"),
        ("timm", "vit_base_patch16_224.augreg2_in21k_ft_in1k"), ("timm", "deit_base_patch16_224.fb_in1k"),
        ("timm", "deit3_base_patch16_224.fb_in1k"), ("timm", "swin_base_patch4_window7_224.ms_in1k"),
        ("timm", "convnext_base.fb_in1k"), ("timm", "convnext_base.fb_in22k_ft_in1k")],
}

# Three larger models fine-tuned on ImageNet-1k (Appendix C), each at its own input resolution (extract_features.py --size).
LARGE = {
    "clip_vit_l14":  ("timm", "vit_large_patch14_clip_224.openai_ft_in1k", 224),
    "siglip_so400m": ("timm", "vit_so400m_patch14_siglip_378.webli_ft_in1k", 378),
    "eva02_l":       ("timm", "eva02_large_patch14_448.mim_m38m_ft_in1k", 448),
}
