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
from utils.NeFedAvg import NeFedAvg_vit
from utils.util import extract_submodel_weight_from_globalM_vitpy


DATASET_KEYS = {
    "cifar10": "cifar10",
    "cifar100": "cifar100",
    "tinyimagenet": "TinyImagenet",
    "tiny": "TinyImagenet",
    "TinyImagenet": "TinyImagenet",
}


NUM_CLASSES = {
    "cifar10": 10,
    "cifar100": 100,
    "TinyImagenet": 200,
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
        self.tgt_idx_to_class = {i: cls for cls, i in self.class_to_tgt_idx.items()}

    def _create_class_idx_dict_val(self):
        annotations = self.val_dir / "val_annotations.txt"
        self.val_img_to_class = {}
        classes = set()
        with open(annotations, "r") as f:
            for line in f:
                words = line.split("\t")
                self.val_img_to_class[words[0]] = words[1]
                classes.add(words[1])
        classes = sorted(classes)
        self.class_to_tgt_idx = {cls: i for i, cls in enumerate(classes)}
        self.tgt_idx_to_class = {i: cls for cls, i in self.class_to_tgt_idx.items()}

    def _make_dataset(self):
        self.images = []
        if self.train:
            roots = [(self.train_dir / cls, self.class_to_tgt_idx[cls]) for cls in self.class_to_tgt_idx]
            for root, target in roots:
                for path in sorted(root.rglob("*.JPEG")):
                    self.images.append((path, target))
        else:
            image_dir = self.val_dir / "images"
            for path in sorted(image_dir.glob("*.JPEG")):
                target = self.class_to_tgt_idx[self.val_img_to_class[path.name]]
                self.images.append((path, target))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path, target = self.images[index]
        with open(path, "rb") as f:
            image = Image.open(f).convert("RGB")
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


class LocalUpdateNeFLViT:
    def __init__(self, args, dataset, indices):
        self.args = args
        worker_kwargs = {}
        if args.workers > 0:
            worker_kwargs["prefetch_factor"] = args.prefetch_factor
            worker_kwargs["persistent_workers"] = args.persistent_workers
        self.loader = DataLoader(
            DatasetSplit(dataset, indices),
            batch_size=args.local_bs,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=args.pin_memory,
            drop_last=False,
            **worker_kwargs,
        )

    def train(self, net):
        net.train()
        net.to(self.args.device)
        optimizer = torch.optim.AdamW(
            net.parameters(),
            lr=self.args.lr,
            weight_decay=self.args.weight_decay,
        )
        epoch_losses = []
        for _ in range(self.args.local_ep):
            batch_losses = []
            for images, labels in self.loader:
                images = images.to(self.args.device, non_blocking=True)
                labels = labels.to(self.args.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = net(images)
                loss = F.cross_entropy(logits, labels)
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


def parse_ratio(text):
    values = [int(x) for x in text.split(":")]
    if len(values) != 4 or any(v <= 0 for v in values):
        raise ValueError("--client-ratio must contain four positive integers, e.g. 4:3:2:1")
    return values


def client_level_map(num_users, ratio):
    total = sum(ratio)
    raw = [num_users * r / total for r in ratio]
    counts = [int(math.floor(x)) for x in raw]
    while sum(counts) < num_users:
        residuals = [raw[i] - counts[i] for i in range(len(counts))]
        counts[int(np.argmax(residuals))] += 1
    levels = []
    for level, count in enumerate(counts):
        levels.extend([level] * count)
    return levels[:num_users], counts


def prefix_mask(depth, total_depth=12):
    return [1 if i < depth else 0 for i in range(total_depth)]


def build_nefl_profile(method, budget_ratios, depths):
    if len(budget_ratios) != 4 or len(depths) != 4:
        raise ValueError("This local NeFL baseline expects exactly four levels.")
    if depths[-1] != 12:
        raise ValueError("The largest NeFL ViT level must use all 12 blocks.")

    method = method.upper()
    if method == "W":
        widths = [math.sqrt(r) for r in budget_ratios]
        masks = [prefix_mask(12) for _ in depths]
    elif method == "DD":
        widths = [1.0 for _ in budget_ratios]
        masks = [prefix_mask(d) for d in depths]
    elif method == "WD":
        widths = []
        masks = []
        for target, depth in zip(budget_ratios, depths):
            depth_ratio = depth / 12.0
            width = math.sqrt(min(1.0, target / depth_ratio))
            widths.append(width)
            masks.append(prefix_mask(depth))
    else:
        raise ValueError(f"Unsupported NeFL method: {method}")
    widths[-1] = 1.0
    masks[-1] = prefix_mask(12)
    return widths, masks


def vit_train_transforms(dataset_key, image_size):
    if dataset_key == "TinyImagenet":
        mean = [0.4802, 0.4481, 0.3975]
        std = [0.2770, 0.2691, 0.2821]
    else:
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    test_tf = transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tf, test_tf


def load_datasets(args):
    dataset_key = normalize_dataset_name(args.dataset)
    train_tf, test_tf = vit_train_transforms(dataset_key, args.image_size)
    if dataset_key == "cifar10":
        train_set = datasets.CIFAR10(args.data_root, train=True, download=args.download, transform=train_tf)
        test_set = datasets.CIFAR10(args.data_root, train=False, download=args.download, transform=test_tf)
    elif dataset_key == "cifar100":
        train_set = datasets.CIFAR100(args.data_root, train=True, download=args.download, transform=train_tf)
        test_set = datasets.CIFAR100(args.data_root, train=False, download=args.download, transform=test_tf)
    else:
        train_set = TinyImageNet(args.tiny_root, train=True, transform=train_tf)
        test_set = TinyImageNet(args.tiny_root, train=False, transform=test_tf)
    return dataset_key, train_set, test_set


def partition_path(args, dataset_key):
    if args.config == "iid":
        suffix = "iid"
    elif args.config:
        suffix = args.config
    else:
        suffix = f"noniid_beta{args.alpha:g}"
    return Path(args.partition_root) / f"{dataset_key}_{args.num_users}_{suffix}.json"


def load_partition(args, dataset_key):
    path = partition_path(args, dataset_key)
    if not path.exists():
        raise FileNotFoundError(f"Partition file not found: {path}")
    with open(path, "r") as f:
        payload = json.load(f)
    train_data = payload["train_data"]
    users = {int(k): [int(i) for i in v] for k, v in train_data.items()}
    if len(users) != args.num_users:
        raise ValueError(f"Partition has {len(users)} users, expected {args.num_users}: {path}")
    return users, path, payload


def init_decoupled_layers(local_models):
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
    return norm_layers, steps, attention_layers


def layer_groups(state_dict):
    common_layers = []
    singular_layers = []
    for key in state_dict.keys():
        if "ln" not in key and "step" not in key and "attention" not in key:
            if "encoder_layer" in key:
                singular_layers.append(key)
            else:
                common_layers.append(key)
    return common_layers, singular_layers


def count_active_params(model, mask):
    active = 0
    total = 0
    for name, param in model.named_parameters():
        numel = param.numel()
        total += numel
        match = re.search(r"encoder\.layers\.encoder_layer_(\d+)\.", name)
        if match and not mask[int(match.group(1))]:
            continue
        active += numel
    return active, total


def describe_profiles(local_models, widths, masks):
    rows = []
    for level, (model, width, mask) in enumerate(zip(local_models, widths, masks), start=1):
        active_params, total_params = count_active_params(model, mask)
        rows.append(
            {
                "level": level,
                "width_ratio": width,
                "hidden_dim": int(model.hidden_dim),
                "mlp_dim": int(model.mlp_dim),
                "active_blocks": [i + 1 for i, flag in enumerate(mask) if flag],
                "exit_block": max([i + 1 for i, flag in enumerate(mask) if flag], default=0),
                "active_params": active_params,
                "physical_params": total_params,
            }
        )
    return rows


def evaluate(model, dataset, args):
    worker_kwargs = {}
    if args.eval_workers > 0:
        worker_kwargs["prefetch_factor"] = args.prefetch_factor
        worker_kwargs["persistent_workers"] = False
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
            pred = logits.argmax(dim=1)
            correct += int((pred == labels).sum().detach().cpu())
            seen += int(labels.numel())
    model.to("cpu")
    return 100.0 * correct / max(seen, 1), loss_total / max(seen, 1)


def evaluate_levels(net_glob, local_models, norm_layers, steps, attention_layers, args, dataset):
    accs = []
    losses = []
    for level, template in enumerate(local_models):
        model = copy.deepcopy(template)
        weights = extract_submodel_weight_from_globalM_vitpy(
            net=net_glob,
            target_net=model,
            Norm_layers=norm_layers,
            Step_layer=steps,
            Attention_layers=attention_layers,
            p=args.ps[level],
            model_i=level,
        )
        model.load_state_dict(weights)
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
    with open(path, "w") as f:
        f.write(
            "round\telapsed_min\ttrain_loss\tlevel1_acc\tlevel2_acc\tlevel3_acc\tlevel4_acc\tweighted_acc\tlevel4_loss\n"
        )


def append_tsv(path, row):
    with open(path, "a") as f:
        f.write(
            "{round}\t{elapsed_min:.4f}\t{train_loss:.6f}\t{level1_acc:.4f}\t{level2_acc:.4f}\t"
            "{level3_acc:.4f}\t{level4_acc:.4f}\t{weighted_acc:.4f}\t{level4_loss:.6f}\n".format(**row)
        )


def log_line(args, text):
    print(text, flush=True)
    with open(args.log_file, "a") as f:
        f.write(text + "\n")


def save_checkpoint(path, round_idx, net_glob, norm_layers, steps, attention_layers, args):
    torch.save(
        {
            "round": round_idx,
            "global_state": net_glob.state_dict(),
            "norm_layers": norm_layers,
            "step_layers": steps,
            "attention_layers": attention_layers,
            "args": vars(args),
        },
        path,
    )


def build_argparser():
    parser = argparse.ArgumentParser(description="Local aligned NeFL ViT-Small baseline runner.")
    parser.add_argument("--dataset", default="cifar100", choices=["cifar10", "cifar100", "TinyImagenet", "tinyimagenet", "tiny"])
    parser.add_argument("--config", default="", help="Partition config, e.g. noniid_beta1, noniid_beta100, iid.")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--num-users", type=int, default=100)
    parser.add_argument("--frac", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--local-ep", type=int, default=5)
    parser.add_argument("--local-bs", type=int, default=0, help="Default: 16 for CIFAR, 50 for Tiny-ImageNet.")
    parser.add_argument("--bs", type=int, default=0, help="Default: same as local_bs.")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eval-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--no-persistent-workers", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--method", default="WD", choices=["W", "DD", "WD"])
    parser.add_argument("--client-ratio", default="4:3:2:1")
    parser.add_argument("--budget-ratios", type=float, nargs=4, default=[0.125, 0.25, 0.5, 1.0])
    parser.add_argument("--depths", type=int, nargs=4, default=[3, 6, 9, 12])
    parser.add_argument("--learnable-step", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--save-final", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--data-root", default="/root/autodl-tmp/SmartFL/data")
    parser.add_argument("--tiny-root", default="/root/autodl-tmp/SmartFL/data")
    parser.add_argument("--partition-root", default="/root/autodl-tmp/FlexFL-main/data")
    parser.add_argument("--output-dir", default="outputs_nefl_vit")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main():
    args = build_argparser().parse_args()
    args.pin_memory = not args.no_pin_memory
    args.persistent_workers = not args.no_persistent_workers
    args.client_ratio_values = parse_ratio(args.client_ratio)
    torch.set_num_threads(max(args.cpu_threads, 1))
    os.environ["OMP_NUM_THREADS"] = str(max(args.cpu_threads, 1))
    os.environ["MKL_NUM_THREADS"] = str(max(args.cpu_threads, 1))
    os.environ["OPENBLAS_NUM_THREADS"] = str(max(args.cpu_threads, 1))
    os.environ["NUMEXPR_NUM_THREADS"] = str(max(args.cpu_threads, 1))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    dataset_key, train_set, test_set = load_datasets(args)
    args.dataset_key = dataset_key
    args.num_classes = NUM_CLASSES[dataset_key]
    if args.local_bs <= 0:
        args.local_bs = 50 if dataset_key == "TinyImagenet" else 16
    if args.bs <= 0:
        args.bs = args.local_bs
    users, part_path, part_payload = load_partition(args, dataset_key)

    args.ps, args.s2D = build_nefl_profile(args.method, args.budget_ratios, args.depths)
    args.num_models = len(args.ps)
    client_levels, client_counts = client_level_map(args.num_users, args.client_ratio_values)
    args.client_level_counts = client_counts

    local_models = [
        my_vit_s_16(
            image_size=args.image_size,
            num_classes=args.num_classes,
            step_size_vector=args.s2D[level],
            width_ratio=args.ps[level],
            learnable_step=args.learnable_step,
        )
        for level in range(args.num_models)
    ]
    norm_layers, steps, attention_layers = init_decoupled_layers(local_models)
    net_glob = copy.deepcopy(local_models[-1])
    w_glob = net_glob.state_dict()
    common_layers, singular_layers = layer_groups(w_glob)
    profiles = describe_profiles(local_models, args.ps, args.s2D)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = args.run_name or f"nefl{args.method.lower()}_vit_{dataset_key}_a{args.alpha:g}"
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
        "backbone": "vit_small_16",
        "dataset": dataset_key,
        "num_classes": args.num_classes,
        "partition_file": str(part_path),
        "partition_meta": {k: v for k, v in part_payload.items() if k != "train_data"},
        "rounds": args.epochs,
        "num_users": args.num_users,
        "frac": args.frac,
        "sampled_clients_per_round": max(int(args.frac * args.num_users), 1),
        "local_ep": args.local_ep,
        "optimizer": "AdamW",
        "lr": args.lr,
        "lr_decay": 1.0,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "local_bs": args.local_bs,
        "bs": args.bs,
        "seed": args.seed,
        "image_size": args.image_size,
        "client_ratio": args.client_ratio,
        "client_level_counts": client_counts,
        "budget_ratios": args.budget_ratios,
        "depths": args.depths,
        "learnable_step": args.learnable_step,
        "width_mode": "nefl_hidden_qkv_width_depth",
        "profile_rows": profiles,
        "data_root": args.data_root,
        "tiny_root": args.tiny_root,
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    log_line(args, f"run_dir: {run_dir}")
    log_line(args, f"dataset={dataset_key} partition={part_path}")
    log_line(args, f"device={args.device} users={args.num_users} frac={args.frac} local_ep={args.local_ep}")
    log_line(args, f"optimizer=AdamW lr={args.lr} wd={args.weight_decay} local_bs={args.local_bs} bs={args.bs}")
    log_line(args, f"client_ratio={args.client_ratio} client_counts={client_counts}")
    for row in profiles:
        log_line(
            args,
            "profile L{level}: width={width_ratio:.6f} hidden={hidden_dim} mlp={mlp_dim} "
            "exit={exit_block} active_params={active_params} physical_params={physical_params}".format(**row),
        )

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
            weights = extract_submodel_weight_from_globalM_vitpy(
                net=net_glob,
                target_net=model,
                Norm_layers=norm_layers,
                Step_layer=steps,
                Attention_layers=attention_layers,
                p=args.ps[model_idx],
                model_i=model_idx,
            )
            model.load_state_dict(weights)
            local = LocalUpdateNeFLViT(args, train_set, users[client_id])
            weight, loss = local.train(model)
            w_locals.append([weight, model_idx])
            losses.append(loss)
            del model, local, weight
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        w_glob, norm_layers, steps, attention_layers = NeFedAvg_vit(
            w_locals,
            norm_layers,
            steps,
            attention_layers,
            args,
            common_layers,
            singular_layers,
            local_models,
        )
        net_glob.load_state_dict(w_glob)
        avg_loss = sum(losses) / max(len(losses), 1)
        sampled_counts = [sampled_levels.count(i) for i in range(args.num_models)]
        log_line(
            args,
            f"round={round_idx} loss={avg_loss:.6f} sampled_levels={sampled_counts} "
            f"round_min={(time.time() - round_start) / 60.0:.2f}",
        )

        should_eval = round_idx == args.epochs or (args.validate_every > 0 and round_idx % args.validate_every == 0)
        if should_eval:
            accs, eval_losses, weighted_acc = evaluate_levels(
                net_glob,
                local_models,
                norm_layers,
                steps,
                attention_layers,
                args,
                test_set,
            )
            elapsed_min = (time.time() - start_time) / 60.0
            row = {
                "round": round_idx,
                "elapsed_min": elapsed_min,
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
                "eval round={round} weighted={weighted_acc:.4f} "
                "L1={level1_acc:.4f} L2={level2_acc:.4f} L3={level3_acc:.4f} L4={level4_acc:.4f}".format(**row),
            )

        if args.save_every > 0 and round_idx % args.save_every == 0:
            save_checkpoint(ckpt_dir / f"round_{round_idx}.pt", round_idx, net_glob, norm_layers, steps, attention_layers, args)

    if args.save_final:
        save_checkpoint(ckpt_dir / "final.pt", args.epochs, net_glob, norm_layers, steps, attention_layers, args)
        log_line(args, f"saved final checkpoint: {ckpt_dir / 'final.pt'}")


if __name__ == "__main__":
    main()
