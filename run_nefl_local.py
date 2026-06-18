#!/usr/bin/env python
import argparse
import copy
import json
import math
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from models.pyvit import my_vit_s_16
from models.resnet import resnet110wd
from models.vgg_nefl import vgg16wd
from utils.NeFedAvg import NeFedAvg, NeFedAvg_vit
from utils.util import extract_submodel_weight_from_globalM, extract_submodel_weight_from_globalM_vitpy


DATASET_KEYS = {
    "cifar10": "cifar10",
    "cifar100": "cifar100",
    "tiny": "TinyImagenet",
    "tinyimagenet": "TinyImagenet",
    "TinyImagenet": "TinyImagenet",
}

NUM_CLASSES = {
    "cifar10": 10,
    "cifar100": 100,
    "TinyImagenet": 200,
}

TARGET_PARAM_BUDGETS = {
    "resnet110": [0.288, 0.506, 0.946, 1.731],
    "vgg16": [5.806, 9.834, 18.424, 33.647],
    "vit": {
        "cifar10": [2.709, 5.417, 10.835, 21.670],
        "cifar100": [2.713, 5.426, 10.852, 21.704],
        "TinyImagenet": [2.718, 5.436, 10.871, 21.743],
    },
}

BACKBONE_KEYS = {
    "resnet": "resnet110",
    "resnet110": "resnet110",
    "vgg": "vgg16",
    "vgg16": "vgg16",
    "vit": "vit",
    "vit_small": "vit",
}


class TinyImageNet(Dataset):
    def __init__(self, root, train=True, transform=None):
        self.root_dir = Path(root) / "tiny-imagenet-200"
        self.train = train
        self.transform = transform
        self.train_dir = self.root_dir / "train"
        self.val_dir = self.root_dir / "val"
        if train:
            self._create_class_idx_dict_train()
        else:
            self._create_class_idx_dict_val()
        self._make_dataset()
        self.targets = [label for _, label in self.images]

    def _create_class_idx_dict_train(self):
        classes = sorted([d.name for d in os.scandir(self.train_dir) if d.is_dir()])
        self.class_to_tgt_idx = {cls: i for i, cls in enumerate(classes)}

    def _create_class_idx_dict_val(self):
        annotations = self.val_dir / "val_annotations.txt"
        self.val_img_to_class = {}
        classes = set()
        with open(annotations, "r") as handle:
            for line in handle:
                words = line.split("\t")
                self.val_img_to_class[words[0]] = words[1]
                classes.add(words[1])
        self.class_to_tgt_idx = {cls: i for i, cls in enumerate(sorted(classes))}

    def _make_dataset(self):
        self.images = []
        if self.train:
            for cls, target in self.class_to_tgt_idx.items():
                for path in sorted((self.train_dir / cls).rglob("*.JPEG")):
                    self.images.append((path, target))
        else:
            for path in sorted((self.val_dir / "images").glob("*.JPEG")):
                self.images.append((path, self.class_to_tgt_idx[self.val_img_to_class[path.name]]))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path, target = self.images[index]
        with open(path, "rb") as handle:
            image = Image.open(handle).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, target


class DatasetSplit(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        return self.dataset[self.indices[item]]


class LocalUpdateNeFL:
    def __init__(self, args, dataset, indices):
        worker_kwargs = {}
        if args.workers > 0:
            worker_kwargs["prefetch_factor"] = args.prefetch_factor
            worker_kwargs["persistent_workers"] = args.persistent_workers
        self.args = args
        self.loader = DataLoader(
            DatasetSplit(dataset, indices),
            batch_size=args.local_bs,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=args.pin_memory,
            drop_last=args.drop_last,
            **worker_kwargs,
        )

    def _optimizer(self, net, round_idx):
        if self.args.optimizer == "sgd":
            return torch.optim.SGD(
                net.parameters(),
                lr=self.args.lr * (self.args.lr_decay ** (round_idx - 1)),
                momentum=self.args.momentum,
                weight_decay=self.args.weight_decay,
            )
        if self.args.optimizer == "adamw":
            return torch.optim.AdamW(net.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        if self.args.optimizer == "adam":
            return torch.optim.Adam(net.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        raise ValueError(f"Unsupported optimizer: {self.args.optimizer}")

    def train(self, net, round_idx):
        net.train()
        net.to(self.args.device)
        optimizer = self._optimizer(net, round_idx)
        epoch_losses = []
        for _ in range(self.args.local_ep):
            batch_losses = []
            for images, labels in self.loader:
                images = images.to(self.args.device, non_blocking=True)
                labels = labels.to(self.args.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = net(images)
                loss = F.cross_entropy(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite local loss at round {round_idx}: {float(loss.detach().cpu())}")
                loss.backward()
                if self.args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), self.args.grad_clip)
                optimizer.step()
                batch_losses.append(float(loss.detach().cpu()))
            epoch_losses.append(sum(batch_losses) / max(len(batch_losses), 1))
        net.to("cpu")
        state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
        return state, sum(epoch_losses) / max(len(epoch_losses), 1)


def normalize_dataset_name(name):
    if name not in DATASET_KEYS:
        raise ValueError(f"Unsupported dataset: {name}")
    return DATASET_KEYS[name]


def normalize_backbone_name(name):
    if name not in BACKBONE_KEYS:
        raise ValueError(f"Unsupported backbone: {name}")
    return BACKBONE_KEYS[name]


def parse_ratio(text):
    values = [int(item) for item in text.split(":")]
    if len(values) != 4 or any(value <= 0 for value in values):
        raise ValueError("--client-ratio must be four positive integers, e.g. 4:3:2:1")
    return values


def client_level_map(num_users, ratio):
    total = sum(ratio)
    raw = [num_users * value / total for value in ratio]
    counts = [int(math.floor(value)) for value in raw]
    while sum(counts) < num_users:
        residuals = [raw[index] - counts[index] for index in range(len(counts))]
        counts[int(np.argmax(residuals))] += 1
    levels = []
    for level, count in enumerate(counts):
        levels.extend([level] * count)
    return levels[:num_users], counts


def format_alpha(alpha):
    alpha_float = float(alpha)
    if alpha_float.is_integer():
        return str(int(alpha_float))
    return str(alpha_float)


def partition_path(args, dataset_key):
    if args.config:
        suffix = args.config
    elif args.iid:
        suffix = "iid"
    else:
        suffix = f"noniid_beta{format_alpha(args.alpha)}"
    return Path(args.partition_root) / f"{dataset_key}_{args.num_users}_{suffix}.json"


def load_partition(args, dataset_key):
    path = partition_path(args, dataset_key)
    if not path.exists():
        raise FileNotFoundError(f"Partition file not found: {path}")
    with open(path, "r") as handle:
        payload = json.load(handle)
    users = {int(key): [int(index) for index in value] for key, value in payload["train_data"].items()}
    if len(users) != args.num_users:
        raise ValueError(f"Partition has {len(users)} users, expected {args.num_users}: {path}")
    return users, path, payload


def train_transforms(dataset_key, backbone, image_size):
    if backbone == "vit":
        if dataset_key == "TinyImagenet":
            mean = [0.4802, 0.4481, 0.3975]
            std = [0.2770, 0.2691, 0.2821]
        else:
            mean = [0.5, 0.5, 0.5]
            std = [0.5, 0.5, 0.5]
        return (
            transforms.Compose(
                [
                    transforms.RandomResizedCrop(image_size, interpolation=InterpolationMode.BICUBIC),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ]
            ),
            transforms.Compose(
                [
                    transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
                    transforms.CenterCrop(image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ]
            ),
        )

    if dataset_key == "cifar10":
        mean = [0.5, 0.5, 0.5]
        std = [0.25, 0.25, 0.25]
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
        return train_transform, test_transform
    if dataset_key == "cifar100":
        mean = [0.5, 0.5, 0.5]
        std = [0.25, 0.25, 0.25]
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
        return train_transform, test_transform

    mean = [0.4802, 0.4481, 0.3975]
    std = [0.2770, 0.2691, 0.2821]
    return (
        transforms.Compose(
            [
                transforms.RandomCrop(64),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        ),
        transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]),
    )


def load_datasets(args, dataset_key, backbone):
    train_tf, test_tf = train_transforms(dataset_key, backbone, args.image_size)
    if dataset_key == "cifar10":
        train_set = datasets.CIFAR10(args.data_root, train=True, download=args.download, transform=train_tf)
        test_set = datasets.CIFAR10(args.data_root, train=False, download=args.download, transform=test_tf)
    elif dataset_key == "cifar100":
        train_set = datasets.CIFAR100(args.data_root, train=True, download=args.download, transform=train_tf)
        test_set = datasets.CIFAR100(args.data_root, train=False, download=args.download, transform=test_tf)
    else:
        train_set = TinyImageNet(args.tiny_root, train=True, transform=train_tf)
        test_set = TinyImageNet(args.tiny_root, train=False, transform=test_tf)
    return train_set, test_set


def prefix_mask(depth, total_depth):
    return [1 if index < depth else 0 for index in range(total_depth)]


def resnet_stage_mask(total_blocks, keep_blocks):
    mask = []
    for keep, total in zip(keep_blocks, total_blocks):
        mask.append([1 if index < keep else 0 for index in range(total)])
    return [mask]


def build_profile(args, backbone):
    method = args.method.upper()
    if backbone == "vit":
        depths = args.vit_depths
        total_depth = 12
        if method == "W":
            widths = [math.sqrt(ratio) for ratio in args.budget_ratios]
            masks = [prefix_mask(total_depth, total_depth) for _ in depths]
        elif method == "DD":
            widths = [1.0] * 4
            masks = [prefix_mask(depth, total_depth) for depth in depths]
        elif method == "WD":
            widths = [
                math.sqrt(min(1.0, target / (depth / total_depth)))
                for target, depth in zip(args.budget_ratios, depths)
            ]
            masks = [prefix_mask(depth, total_depth) for depth in depths]
        else:
            raise ValueError(f"Unsupported NeFL method: {method}")
        widths[-1] = 1.0
        masks[-1] = prefix_mask(total_depth, total_depth)
        return widths, masks

    if backbone == "vgg16":
        depths = args.vgg_depths
        total_depth = 13
        if method == "W":
            widths = [math.sqrt(ratio) for ratio in args.budget_ratios]
            masks = [prefix_mask(total_depth, total_depth) for _ in depths]
        elif method == "DD":
            widths = [1.0] * 4
            masks = [prefix_mask(depth, total_depth) for depth in depths]
        elif method == "WD":
            widths = [
                math.sqrt(min(1.0, target / (depth / total_depth)))
                for target, depth in zip(args.budget_ratios, depths)
            ]
            masks = [prefix_mask(depth, total_depth) for depth in depths]
        else:
            raise ValueError(f"Unsupported NeFL method: {method}")
        widths[-1] = 1.0
        masks[-1] = prefix_mask(total_depth, total_depth)
        return widths, masks

    if backbone == "resnet110":
        stage_blocks = [18, 18, 18]
        keeps = args.resnet_keeps
        if method == "W":
            widths = [math.sqrt(ratio) for ratio in args.budget_ratios]
            masks = [resnet_stage_mask(stage_blocks, stage_blocks) for _ in keeps]
        elif method == "DD":
            widths = [1.0] * 4
            masks = [resnet_stage_mask(stage_blocks, keep) for keep in keeps]
        elif method == "WD":
            widths = [math.sqrt(value) for value in args.resnet_width_squares]
            masks = [resnet_stage_mask(stage_blocks, keep) for keep in keeps]
        else:
            raise ValueError(f"Unsupported NeFL method: {method}")
        widths[-1] = 1.0
        masks[-1] = resnet_stage_mask(stage_blocks, stage_blocks)
        return widths, masks

    raise ValueError(f"Unsupported backbone: {backbone}")


def target_param_budgets(backbone, dataset_key):
    if backbone == "vit":
        return [int(round(value * 1e6)) for value in TARGET_PARAM_BUDGETS["vit"][dataset_key]]
    return [int(round(value * 1e6)) for value in TARGET_PARAM_BUDGETS[backbone]]


def ceil_channels(value):
    return max(1, int(math.ceil(value)))


def estimate_vgg_active_params(width, mask, num_classes):
    base_channels = [64, 64, 128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 512]
    channels = [ceil_channels(channel * width) for channel in base_channels]
    active = 0
    in_channels = 3
    deepest_active_channels = 3
    for active_block, out_channels in zip(mask, channels):
        if active_block:
            active += out_channels * in_channels * 3 * 3
            active += out_channels  # conv bias
            active += 2 * out_channels  # batchnorm affine params
            active += 1  # NeFL step scalar
            deepest_active_channels = out_channels
            in_channels = out_channels
    hidden1 = ceil_channels(4096 * width)
    hidden2 = ceil_channels(4096 * width)
    active += deepest_active_channels * hidden1 + hidden1
    active += hidden1 * hidden2 + hidden2
    active += hidden2 * num_classes + num_classes
    return active


def solve_widths_to_param_budgets(args, backbone, dataset_key, widths, masks):
    if not args.align_param_budgets:
        return widths
    targets = target_param_budgets(backbone, dataset_key)
    solved = []
    lower_bound = args.min_width

    def active_params_at(level, width):
        if backbone == "vgg16":
            return estimate_vgg_active_params(width, masks[level], args.num_classes)
        temp_args = copy.copy(args)
        temp_args.ps = [width, width, width, 1.0]
        model = build_models(temp_args, backbone, dataset_key, [width] * 4, masks)[level]
        active_params, _ = active_params_for_model(backbone, model, masks[level])
        del model
        return active_params

    for level in range(4):
        if level == 3:
            solved.append(1.0)
            continue
        min_step = int(math.ceil(max(args.min_width, lower_bound) * 1000))
        max_step = 1000
        best_step = None
        best_params = None
        if args.param_budget_upper_bound:
            lo, hi = min_step, max_step
            while lo <= hi:
                mid = (lo + hi) // 2
                active_params = active_params_at(level, mid / 1000.0)
                if active_params <= targets[level]:
                    best_step = mid
                    best_params = active_params
                    lo = mid + 1
                else:
                    hi = mid - 1
        if best_step is None:
            center = int(round(widths[level] * 1000))
        else:
            center = best_step
        best_width = center / 1000.0
        best_score = None
        for step in range(max(min_step, center - 20), min(max_step, center + 20) + 1):
            candidate = step / 1000.0
            active_params = active_params_at(level, candidate)
            if args.param_budget_upper_bound and active_params > targets[level]:
                continue
            score = abs(active_params - targets[level])
            if best_score is None or score < best_score or (score == best_score and active_params <= targets[level]):
                best_width = candidate
                best_params = active_params
                best_score = score
        if best_params is None:
            for step in range(max(min_step, center - 20), min(max_step, center + 20) + 1):
                candidate = step / 1000.0
                active_params = active_params_at(level, candidate)
                score = abs(active_params - targets[level])
                if best_score is None or score < best_score:
                    best_width = candidate
                    best_params = active_params
                    best_score = score
        best_width = max(best_width, lower_bound)
        solved.append(best_width)
        lower_bound = best_width
    return solved


def build_models(args, backbone, dataset_key, widths, masks):
    if backbone == "vit":
        return [
            my_vit_s_16(
                image_size=args.image_size,
                num_classes=args.num_classes,
                step_size_vector=masks[level],
                width_ratio=widths[level],
                learnable_step=args.learnable_step,
            )
            for level in range(4)
        ]
    if backbone == "resnet110":
        return [
            resnet110wd(
                masks[level][0],
                widths[level],
                args.learnable_step,
                args.num_classes,
            )
            for level in range(4)
        ]
    if backbone == "vgg16":
        return [
            vgg16wd(
                masks[level],
                widths[level],
                args.learnable_step,
                args.num_classes,
                num_channels=3,
                tiny=dataset_key == "TinyImagenet",
            )
            for level in range(4)
        ]
    raise ValueError(f"Unsupported backbone: {backbone}")


def init_side_layers(local_models, backbone):
    if backbone == "vit":
        norm_layers = []
        steps = []
        attention_layers = []
        for model in local_models:
            norm = {}
            step = {}
            attention = {}
            for key, value in model.state_dict().items():
                if "ln" in key:
                    norm[key] = copy.deepcopy(value)
                elif "step" in key:
                    step[key] = copy.deepcopy(value)
                elif "atten" in key:
                    attention[key] = copy.deepcopy(value)
            norm_layers.append(norm)
            steps.append(step)
            attention_layers.append(attention)
        return {"norm": norm_layers, "step": steps, "attention": attention_layers}

    bn_layers = []
    steps = []
    heads = []
    for model in local_models:
        bn = {}
        step = {}
        head = {}
        for key, value in model.state_dict().items():
            if backbone == "vgg16" and key.startswith("classifier."):
                head[key] = copy.deepcopy(value)
            elif "step" in key:
                step[key] = copy.deepcopy(value)
            elif backbone == "resnet110" and len(value.shape) <= 1 and key != "fc.bias":
                bn[key] = copy.deepcopy(value)
            elif backbone == "vgg16" and ".bn." in key and len(value.shape) <= 1:
                bn[key] = copy.deepcopy(value)
        bn_layers.append(bn)
        steps.append(step)
        heads.append(head)
    side_layers = {"bn": bn_layers, "step": steps}
    if backbone == "vgg16":
        side_layers["head"] = heads
    return side_layers


def layer_groups(state_dict, backbone):
    if backbone == "vit":
        common = []
        singular = []
        for key in state_dict.keys():
            if "ln" not in key and "step" not in key and "attention" not in key:
                if "encoder_layer" in key:
                    singular.append(key)
                else:
                    common.append(key)
        return common, singular

    if backbone == "resnet110":
        common = []
        singular = []
        for key in state_dict.keys():
            if "bn" not in key and "downsample.1" not in key and "step" not in key:
                if "layer" in key:
                    singular.append(key)
                else:
                    common.append(key)
        return common, singular

    return list(state_dict.keys()), []


def safe_div(value, denom):
    return value / denom if denom else value


def nested_avg_like_vit(w_locals, local_models, args):
    w_avg = copy.deepcopy(w_locals[0][0])
    model_indices = [item[1] for item in w_locals[1:]]
    if not model_indices:
        return w_avg
    counts = [model_indices.count(index) for index in range(args.num_models)]
    acc_num = [len(model_indices)] * (args.num_models + 1)
    for index in range(args.num_models):
        acc_num[index + 1] = acc_num[index] - counts[index]

    max_model_idx = max(model_indices)
    for key in w_avg.keys():
        if not torch.is_tensor(w_avg[key]) or len(w_avg[key].shape) == 0:
            w_avg[key] = w_locals[0][0][key]
            continue
        if key.startswith("classifier."):
            # VGG exits attach classifiers to different-depth features, so their
            # weights are level-local side heads rather than shared trunk slices.
            continue
        shape = local_models[max_model_idx].state_dict()[key].shape
        if len(shape) == 4:
            w_avg[key][0:shape[0], 0:shape[1], :, :] = 0
        elif len(shape) == 2:
            if key.endswith("classifier.6.weight") or key.endswith("classifier.weight"):
                w_avg[key][:, 0:shape[1]] = 0
            else:
                w_avg[key][0:shape[0], 0:shape[1]] = 0
        elif len(shape) == 1:
            if key.endswith("classifier.6.bias") or key.endswith("classifier.bias"):
                w_avg[key] = 0 * w_avg[key]
            else:
                w_avg[key][0:shape[0]] = 0

    for key in w_avg.keys():
        if not torch.is_tensor(w_avg[key]) or len(w_avg[key].shape) == 0:
            continue
        if key.startswith("classifier."):
            continue
        shape_full = w_avg[key].shape
        for item in w_locals[1:]:
            state, model_idx = item
            for part in range(model_idx + 1):
                low_shape = None if part == 0 else local_models[part - 1].state_dict()[key].shape
                high_shape = local_models[part].state_dict()[key].shape
                denom = acc_num[part]
                if denom == 0:
                    continue
                if len(shape_full) == 4:
                    lo_o = 0 if low_shape is None else low_shape[0]
                    hi_o = high_shape[0]
                    lo_i = 0 if low_shape is None else low_shape[1]
                    hi_i = high_shape[1]
                    if key.endswith("features.0.conv.weight") or key.endswith("conv1.weight"):
                        w_avg[key][lo_o:hi_o, :, :, :] += state[key][lo_o:hi_o, :, :, :] / denom
                    else:
                        w_avg[key][lo_o:hi_o, lo_i:hi_i, :, :] += state[key][lo_o:hi_o, lo_i:hi_i, :, :] / denom
                        if part != 0:
                            w_avg[key][0:lo_o, lo_i:hi_i, :, :] += state[key][0:lo_o, lo_i:hi_i, :, :] / denom
                            w_avg[key][lo_o:hi_o, 0:lo_i, :, :] += state[key][lo_o:hi_o, 0:lo_i, :, :] / denom
                elif len(shape_full) == 2:
                    lo_o = 0 if low_shape is None else low_shape[0]
                    hi_o = high_shape[0]
                    lo_i = 0 if low_shape is None else low_shape[1]
                    hi_i = high_shape[1]
                    if key.endswith("classifier.6.weight") or key.endswith("classifier.weight"):
                        w_avg[key][:, lo_i:hi_i] += state[key][:, lo_i:hi_i] / denom
                    else:
                        w_avg[key][lo_o:hi_o, lo_i:hi_i] += state[key][lo_o:hi_o, lo_i:hi_i] / denom
                        if part != 0:
                            w_avg[key][0:lo_o, lo_i:hi_i] += state[key][0:lo_o, lo_i:hi_i] / denom
                            w_avg[key][lo_o:hi_o, 0:lo_i] += state[key][lo_o:hi_o, 0:lo_i] / denom
                elif len(shape_full) == 1:
                    if key.endswith("classifier.6.bias") or key.endswith("classifier.bias"):
                        w_avg[key] += state[key] / acc_num[0]
                    else:
                        lo = 0 if low_shape is None else low_shape[0]
                        hi = high_shape[0]
                        w_avg[key][lo:hi] += state[key][lo:hi] / denom
    return w_avg


def extract_vgg_weights(net_glob, target_model, side_layers, model_idx):
    state = target_model.state_dict()
    parent = net_glob.state_dict()
    for key in parent.keys():
        shape = state[key].shape
        if key in side_layers.get("head", [{}])[model_idx]:
            state[key] = side_layers["head"][model_idx][key]
        elif key in side_layers["bn"][model_idx]:
            state[key] = side_layers["bn"][model_idx][key]
        elif key in side_layers["step"][model_idx]:
            state[key] = side_layers["step"][model_idx][key]
        elif len(shape) == 4:
            state[key] = parent[key][0:shape[0], 0:shape[1], :, :]
        elif len(shape) == 2:
            if key.endswith("classifier.6.weight") or key.endswith("classifier.weight"):
                state[key] = parent[key][:, 0:shape[1]]
            else:
                state[key] = parent[key][0:shape[0], 0:shape[1]]
        elif len(shape) == 1:
            if key.endswith("classifier.6.bias") or key.endswith("classifier.bias"):
                state[key] = parent[key]
            else:
                state[key] = parent[key][0:shape[0]]
    return state


def update_vgg_side_layers(w_locals, side_layers, args):
    model_indices = [item[1] for item in w_locals[1:]]
    counts = [model_indices.count(index) for index in range(args.num_models)]
    for level in range(args.num_models):
        if counts[level] == 0:
            continue
        for key in side_layers["bn"][level].keys():
            side_layers["bn"][level][key] = 0 * side_layers["bn"][level][key]
        for key in side_layers["step"][level].keys():
            side_layers["step"][level][key] = 0 * side_layers["step"][level][key]
        for key in side_layers.get("head", [{}])[level].keys():
            side_layers["head"][level][key] = 0 * side_layers["head"][level][key]
    for state, level in w_locals[1:]:
        if counts[level] == 0:
            continue
        for key in side_layers["bn"][level].keys():
            if torch.is_floating_point(side_layers["bn"][level][key]):
                side_layers["bn"][level][key] += state[key] / counts[level]
            else:
                side_layers["bn"][level][key] = state[key].clone()
        for key in side_layers["step"][level].keys():
            side_layers["step"][level][key] += state[key] / counts[level]
        for key in side_layers.get("head", [{}])[level].keys():
            side_layers["head"][level][key] += state[key] / counts[level]


def aggregate(backbone, w_locals, side_layers, args, common_layers, singular_layers, local_models):
    if backbone == "vit":
        w_glob, norm, step, attention = NeFedAvg_vit(
            w_locals,
            side_layers["norm"],
            side_layers["step"],
            side_layers["attention"],
            args,
            common_layers,
            singular_layers,
            local_models,
        )
        side_layers["norm"] = norm
        side_layers["step"] = step
        side_layers["attention"] = attention
        return w_glob
    if backbone == "resnet110":
        w_glob, bn, step = NeFedAvg(
            w_locals,
            side_layers["bn"],
            side_layers["step"],
            args,
            common_layers,
            singular_layers,
        )
        side_layers["bn"] = bn
        side_layers["step"] = step
        return w_glob
    update_vgg_side_layers(w_locals, side_layers, args)
    w_glob = nested_avg_like_vit(w_locals, local_models, args)
    for key, value in side_layers["head"][-1].items():
        w_glob[key] = value.clone()
    return w_glob


def extract_weights(backbone, net_glob, target_model, side_layers, args, model_idx):
    if backbone == "vit":
        return extract_submodel_weight_from_globalM_vitpy(
            net=net_glob,
            target_net=target_model,
            Norm_layers=side_layers["norm"],
            Step_layer=side_layers["step"],
            Attention_layers=side_layers["attention"],
            p=args.ps[model_idx],
            model_i=model_idx,
        )
    if backbone == "resnet110":
        return extract_submodel_weight_from_globalM(
            net=net_glob,
            BN_layer=side_layers["bn"],
            Step_layer=side_layers["step"],
            p=args.ps[model_idx],
            model_i=model_idx,
        )
    return extract_vgg_weights(net_glob, target_model, side_layers, model_idx)


def active_params_for_model(backbone, model, mask):
    active = 0
    total = 0
    for name, param in model.named_parameters():
        numel = param.numel()
        total += numel
        include = True
        if backbone == "vit":
            match = re.search(r"encoder\.layers\.encoder_layer_(\d+)\.", name)
            include = not match or bool(mask[int(match.group(1))])
        elif backbone == "resnet110":
            match = re.search(r"layer([123])\.(\d+)\.", name)
            if match:
                include = bool(mask[0][int(match.group(1)) - 1][int(match.group(2))])
        elif backbone == "vgg16":
            match = re.search(r"features\.(\d+)\.", name)
            include = not match or bool(mask[int(match.group(1))])
        if include:
            active += numel
    return active, total


def describe_profiles(backbone, local_models, widths, masks):
    rows = []
    for level, (model, width, mask) in enumerate(zip(local_models, widths, masks), start=1):
        active_params, physical_params = active_params_for_model(backbone, model, mask)
        if backbone == "resnet110":
            active_blocks = [sum(stage) for stage in mask[0]]
            exit_info = f"stage_blocks={active_blocks}"
        else:
            active_blocks = [index + 1 for index, value in enumerate(mask) if value]
            exit_info = max(active_blocks, default=0)
        rows.append(
            {
                "level": level,
                "width_ratio": width,
                "exit": exit_info,
                "active_blocks": active_blocks,
                "active_params": active_params,
                "physical_params": physical_params,
            }
        )
    return rows


def evaluate(model, dataset, args):
    worker_kwargs = {}
    if args.eval_workers > 0:
        worker_kwargs["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(
        dataset,
        batch_size=args.bs,
        shuffle=False,
        num_workers=args.eval_workers,
        pin_memory=args.pin_memory,
        **worker_kwargs,
    )
    model.eval()
    model.to(args.device)
    correct = 0
    loss_total = 0.0
    seen = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(args.device, non_blocking=True)
            labels = labels.to(args.device, non_blocking=True)
            logits, _ = model(images)
            loss_total += float(F.cross_entropy(logits, labels, reduction="sum").detach().cpu())
            correct += int((logits.argmax(dim=1) == labels).sum().detach().cpu())
            seen += int(labels.numel())
    model.to("cpu")
    return 100.0 * correct / max(seen, 1), loss_total / max(seen, 1)


def evaluate_levels(backbone, net_glob, local_models, side_layers, args, dataset):
    accs = []
    losses = []
    for level, template in enumerate(local_models):
        model = copy.deepcopy(template)
        model.load_state_dict(extract_weights(backbone, net_glob, model, side_layers, args, level))
        acc, loss = evaluate(model, dataset, args)
        accs.append(acc)
        losses.append(loss)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    ratio = np.array(args.client_ratio_values, dtype=np.float64)
    weighted = float(np.dot(np.array(accs), ratio) / ratio.sum())
    return accs, losses, weighted


def write_tsv_header(path):
    with open(path, "w") as handle:
        handle.write("round\telapsed_min\ttrain_loss\tlevel1_acc\tlevel2_acc\tlevel3_acc\tlevel4_acc\tweighted_acc\tlevel4_loss\n")


def append_tsv(path, row):
    with open(path, "a") as handle:
        handle.write(
            "{round}\t{elapsed_min:.4f}\t{train_loss:.6f}\t{level1_acc:.4f}\t{level2_acc:.4f}\t"
            "{level3_acc:.4f}\t{level4_acc:.4f}\t{weighted_acc:.4f}\t{level4_loss:.6f}\n".format(**row)
        )


def log_line(args, text):
    print(text, flush=True)
    with open(args.log_file, "a") as handle:
        handle.write(text + "\n")


def save_checkpoint(path, round_idx, net_glob, side_layers, args):
    torch.save(
        {
            "round": round_idx,
            "global_state": net_glob.state_dict(),
            "side_layers": side_layers,
            "args": vars(args),
        },
        path,
    )


def build_argparser():
    parser = argparse.ArgumentParser(description="Local aligned NeFL baseline runner.")
    parser.add_argument("--backbone", default="vit", choices=["resnet", "resnet110", "vgg", "vgg16", "vit", "vit_small"])
    parser.add_argument("--dataset", default="cifar100", choices=["cifar10", "cifar100", "TinyImagenet", "tinyimagenet", "tiny"])
    parser.add_argument("--config", default="")
    parser.add_argument("--iid", action="store_true")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--method", default="WD", choices=["W", "DD", "WD"])
    parser.add_argument("--num-users", type=int, default=100)
    parser.add_argument("--frac", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--local-ep", type=int, default=5)
    parser.add_argument("--local-bs", type=int, default=0)
    parser.add_argument("--bs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-decay", type=float, default=None)
    parser.add_argument("--momentum", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--optimizer", choices=["sgd", "adam", "adamw"], default=None)
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eval-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--no-persistent-workers", action="store_true")
    parser.add_argument("--drop-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--client-ratio", default="4:3:2:1")
    parser.add_argument("--budget-ratios", type=float, nargs=4, default=[0.125, 0.25, 0.5, 1.0])
    parser.add_argument("--align-param-budgets", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--param-budget-upper-bound", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-width", type=float, default=0.05)
    parser.add_argument("--vit-depths", type=int, nargs=4, default=[3, 6, 9, 12])
    parser.add_argument("--vgg-depths", type=int, nargs=4, default=[4, 7, 10, 13])
    parser.add_argument(
        "--resnet-keeps",
        type=int,
        nargs=12,
        default=[8, 8, 8, 12, 12, 12, 14, 14, 14, 18, 18, 18],
        help="Four triples of kept blocks for the three ResNet110 stages.",
    )
    parser.add_argument(
        "--resnet-width-squares",
        type=float,
        nargs=4,
        default=[0.457252561, 0.603830987, 0.774235493, 1.0],
        help="NeFL ResNet110 WD width^2 profile from the original NeFL specs, adapted to four levels.",
    )
    parser.add_argument("--learnable-step", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--save-final", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--data-root", default="/root/autodl-tmp/SmartFL/data")
    parser.add_argument("--tiny-root", default="/root/autodl-tmp/SmartFL/data")
    parser.add_argument("--partition-root", default="/root/autodl-tmp/FlexFL-main/data")
    parser.add_argument("--output-dir", default="outputs_nefl")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def apply_aligned_defaults(args, backbone, dataset_key):
    if backbone == "vit":
        if args.local_bs <= 0:
            args.local_bs = 50 if dataset_key == "TinyImagenet" else 16
        if args.bs <= 0:
            args.bs = args.local_bs
        args.optimizer = args.optimizer or "adamw"
        args.lr = 5e-4 if args.lr is None else args.lr
        args.lr_decay = 1.0 if args.lr_decay is None else args.lr_decay
        args.weight_decay = 0.05 if args.weight_decay is None else args.weight_decay
    else:
        if args.local_bs <= 0:
            args.local_bs = 50
        if args.bs <= 0:
            args.bs = 128
        args.optimizer = args.optimizer or "sgd"
        args.lr = 0.01 if args.lr is None else args.lr
        args.lr_decay = 0.998 if args.lr_decay is None else args.lr_decay
        args.weight_decay = 1e-4 if args.weight_decay is None else args.weight_decay
        if backbone == "vgg16":
            # VGG has no residual/ODE shortcut, so learning NeFL step scalars
            # turns into unconstrained per-block gain and quickly produces NaNs.
            args.learnable_step = False


def main():
    args = build_argparser().parse_args()
    backbone = normalize_backbone_name(args.backbone)
    dataset_key = normalize_dataset_name(args.dataset)
    args.backbone_key = backbone
    args.dataset_key = dataset_key
    args.num_classes = NUM_CLASSES[dataset_key]
    args.client_ratio_values = parse_ratio(args.client_ratio)
    args.pin_memory = not args.no_pin_memory
    args.persistent_workers = not args.no_persistent_workers
    if len(args.resnet_keeps) != 12:
        raise ValueError("--resnet-keeps must contain 12 integers: four triples.")
    args.resnet_keeps = [args.resnet_keeps[index:index + 3] for index in range(0, 12, 3)]
    apply_aligned_defaults(args, backbone, dataset_key)

    os.environ["OMP_NUM_THREADS"] = str(max(args.cpu_threads, 1))
    os.environ["MKL_NUM_THREADS"] = str(max(args.cpu_threads, 1))
    os.environ["OPENBLAS_NUM_THREADS"] = str(max(args.cpu_threads, 1))
    os.environ["NUMEXPR_NUM_THREADS"] = str(max(args.cpu_threads, 1))
    torch.set_num_threads(max(args.cpu_threads, 1))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    train_set, test_set = load_datasets(args, dataset_key, backbone)
    users, part_path, part_payload = load_partition(args, dataset_key)
    args.ps, args.s2D = build_profile(args, backbone)
    args.ps = solve_widths_to_param_budgets(args, backbone, dataset_key, args.ps, args.s2D)
    args.num_models = len(args.ps)
    client_levels, client_counts = client_level_map(args.num_users, args.client_ratio_values)
    args.client_level_counts = client_counts

    local_models = build_models(args, backbone, dataset_key, args.ps, args.s2D)
    side_layers = init_side_layers(local_models, backbone)
    net_glob = copy.deepcopy(local_models[-1])
    w_glob = net_glob.state_dict()
    common_layers, singular_layers = layer_groups(w_glob, backbone)
    profiles = describe_profiles(backbone, local_models, args.ps, args.s2D)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = args.run_name or f"nefl{args.method.lower()}_{backbone}_{dataset_key}_a{format_alpha(args.alpha)}"
    run_dir = Path(args.output_dir) / timestamp / name
    run_dir.mkdir(parents=True, exist_ok=True)
    args.log_file = str(run_dir / "train.log")
    summary_path = run_dir / "summary.tsv"
    metadata_path = run_dir / "metadata.json"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    write_tsv_header(summary_path)

    metadata = {
        "method": f"NeFL-{args.method}",
        "backbone": backbone,
        "dataset": dataset_key,
        "num_classes": args.num_classes,
        "partition_file": str(part_path),
        "partition_meta": {key: value for key, value in part_payload.items() if key != "train_data"},
        "rounds": args.epochs,
        "num_users": args.num_users,
        "frac": args.frac,
        "sampled_clients_per_round": max(int(args.frac * args.num_users), 1),
        "local_ep": args.local_ep,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "lr_decay": args.lr_decay,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "local_bs": args.local_bs,
        "bs": args.bs,
        "seed": args.seed,
        "image_size": args.image_size if backbone == "vit" else (64 if dataset_key == "TinyImagenet" else 32),
        "client_ratio": args.client_ratio,
        "client_level_counts": client_counts,
        "budget_ratios": args.budget_ratios,
        "target_param_budgets": target_param_budgets(backbone, dataset_key),
        "align_param_budgets": args.align_param_budgets,
        "param_budget_upper_bound": args.param_budget_upper_bound,
        "learnable_step": args.learnable_step,
        "width_mode": "nefl_width_depth",
        "profile_rows": profiles,
        "data_root": args.data_root,
        "tiny_root": args.tiny_root,
    }
    with open(metadata_path, "w") as handle:
        json.dump(metadata, handle, indent=2)

    log_line(args, f"run_dir: {run_dir}")
    log_line(args, f"backbone={backbone} dataset={dataset_key} partition={part_path}")
    log_line(args, f"device={args.device} users={args.num_users} frac={args.frac} local_ep={args.local_ep}")
    log_line(args, f"optimizer={args.optimizer} lr={args.lr} lr_decay={args.lr_decay} wd={args.weight_decay} local_bs={args.local_bs} bs={args.bs}")
    log_line(args, f"client_ratio={args.client_ratio} client_counts={client_counts}")
    for row in profiles:
        log_line(args, f"profile L{row['level']}: width={row['width_ratio']:.6f} exit={row['exit']} active_params={row['active_params']} physical_params={row['physical_params']}")

    if args.dry_run:
        log_line(args, "dry-run: exit before training")
        return

    rng = np.random.default_rng(args.seed)
    start_time = time.time()
    for round_idx in range(1, args.epochs + 1):
        round_start = time.time()
        sampled = rng.choice(args.num_users, max(int(args.frac * args.num_users), 1), replace=False)
        w_locals = [[copy.deepcopy(w_glob), args.num_models - 1]]
        losses = []
        sampled_levels = []
        for client_id in sampled:
            client_id = int(client_id)
            model_idx = client_levels[client_id]
            sampled_levels.append(model_idx)
            model = copy.deepcopy(local_models[model_idx])
            model.load_state_dict(extract_weights(backbone, net_glob, model, side_layers, args, model_idx))
            local = LocalUpdateNeFL(args, train_set, users[client_id])
            weight, loss = local.train(model, round_idx)
            w_locals.append([weight, model_idx])
            losses.append(loss)
            del model, local, weight
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        w_glob = aggregate(backbone, w_locals, side_layers, args, common_layers, singular_layers, local_models)
        net_glob.load_state_dict(w_glob)
        avg_loss = sum(losses) / max(len(losses), 1)
        sampled_counts = [sampled_levels.count(index) for index in range(args.num_models)]
        log_line(
            args,
            f"round={round_idx} loss={avg_loss:.6f} sampled_levels={sampled_counts} "
            f"round_min={(time.time() - round_start) / 60.0:.2f}",
        )
        should_eval = round_idx == args.epochs or (args.validate_every > 0 and round_idx % args.validate_every == 0)
        if should_eval:
            accs, eval_losses, weighted_acc = evaluate_levels(backbone, net_glob, local_models, side_layers, args, test_set)
            row = {
                "round": round_idx,
                "elapsed_min": (time.time() - start_time) / 60.0,
                "train_loss": avg_loss,
                "level1_acc": accs[0],
                "level2_acc": accs[1],
                "level3_acc": accs[2],
                "level4_acc": accs[3],
                "weighted_acc": weighted_acc,
                "level4_loss": eval_losses[3],
            }
            append_tsv(summary_path, row)
            log_line(
                args,
                "eval round={round} weighted={weighted_acc:.4f} L1={level1_acc:.4f} "
                "L2={level2_acc:.4f} L3={level3_acc:.4f} L4={level4_acc:.4f}".format(**row),
            )
        if args.save_every > 0 and round_idx % args.save_every == 0:
            save_checkpoint(ckpt_dir / f"round_{round_idx}.pt", round_idx, net_glob, side_layers, args)

    if args.save_final:
        save_checkpoint(ckpt_dir / "final.pt", args.epochs, net_glob, side_layers, args)
        log_line(args, f"saved final checkpoint: {ckpt_dir / 'final.pt'}")


if __name__ == "__main__":
    main()
