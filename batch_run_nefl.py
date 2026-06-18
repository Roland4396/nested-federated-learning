#!/usr/bin/env python
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_BACKBONES = ["resnet", "vgg", "vit"]
DEFAULT_DATASETS = ["cifar10", "cifar100", "TinyImagenet"]
DEFAULT_CONFIGS = ["noniid_beta1", "noniid_beta100"]


@dataclass
class Experiment:
    backbone: str
    dataset: str
    config: str

    @property
    def alpha(self):
        if self.config == "noniid_beta1":
            return "1"
        if self.config == "noniid_beta100":
            return "100"
        raise ValueError(f"Unsupported config: {self.config}")

    @property
    def name(self):
        return f"neflwd_{self.backbone}_{self.dataset.lower()}_{self.config}"


def parse_args():
    parser = argparse.ArgumentParser(description="Batch runner for the local aligned NeFL baseline.")
    parser.add_argument("--backbones", nargs="+", default=DEFAULT_BACKBONES, choices=DEFAULT_BACKBONES)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, choices=DEFAULT_DATASETS)
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, choices=DEFAULT_CONFIGS)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--num-users", type=int, default=100)
    parser.add_argument("--frac", type=float, default=0.1)
    parser.add_argument("--local-ep", type=int, default=5)
    parser.add_argument("--client-ratio", default="4:3:2:1")
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eval-workers", type=int, default=2)
    parser.add_argument("--cpu-threads-per-job", type=int, default=4)
    parser.add_argument("--output-dir", default="outputs_nefl_batch")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_experiments(args):
    return [
        Experiment(backbone=backbone, dataset=dataset, config=config)
        for backbone in args.backbones
        for dataset in args.datasets
        for config in args.configs
    ]


def find_existing_successes(output_dir):
    successes = set()
    for summary in Path(output_dir).glob("**/summary.tsv"):
        try:
            with open(summary, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
        except OSError:
            continue
        if rows and rows[-1].get("level4_acc", ""):
            parent = summary.parent.name
            successes.add(parent)
    return successes


def build_env(args):
    env = os.environ.copy()
    threads = str(max(1, args.cpu_threads_per_job))
    env["OMP_NUM_THREADS"] = threads
    env["MKL_NUM_THREADS"] = threads
    env["OPENBLAS_NUM_THREADS"] = threads
    env["NUMEXPR_NUM_THREADS"] = threads
    return env


def build_command(exp, args, run_root):
    cmd = [
        sys.executable,
        "run_nefl_local.py",
        "--backbone", exp.backbone,
        "--dataset", exp.dataset,
        "--config", exp.config,
        "--alpha", exp.alpha,
        "--epochs", str(args.epochs),
        "--num-users", str(args.num_users),
        "--frac", str(args.frac),
        "--local-ep", str(args.local_ep),
        "--client-ratio", args.client_ratio,
        "--validate-every", str(args.validate_every),
        "--workers", str(args.workers),
        "--eval-workers", str(args.eval_workers),
        "--cpu-threads", str(args.cpu_threads_per_job),
        "--gpu", str(args.gpu),
        "--output-dir", str(run_root),
        "--run-name", exp.name,
    ]
    return cmd


def dump_summary(path, results):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)


def dump_summary_tsv(path, results):
    columns = ["name", "backbone", "dataset", "config", "success", "returncode", "elapsed_minutes", "log", "skip_reason"]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in results:
            handle.write("\t".join(str(row.get(column, "")) for column in columns) + "\n")


def main():
    args = parse_args()
    experiments = build_experiments(args)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_root = Path(args.output_dir) / timestamp
    log_dir = run_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    existing_successes = find_existing_successes(args.output_dir) if args.skip_existing else set()
    env = build_env(args)

    pending = []
    results = []
    for exp in experiments:
        if args.skip_existing and exp.name in existing_successes:
            print(f"[skip] {exp.name}")
            results.append(
                {
                    "name": exp.name,
                    "backbone": exp.backbone,
                    "dataset": exp.dataset,
                    "config": exp.config,
                    "success": True,
                    "returncode": 0,
                    "elapsed_minutes": 0.0,
                    "log": "",
                    "skip_reason": "existing successful summary",
                }
            )
            continue
        pending.append(exp)

    print(f"total experiments: {len(experiments)}")
    print(f"pending experiments: {len(pending)}")
    print(f"output dir: {run_root}")
    if args.dry_run:
        for exp in pending:
            print(" ".join(build_command(exp, args, run_root)))
        return

    running = []
    queue = list(pending)
    while queue or running:
        while queue and len(running) < args.max_parallel:
            exp = queue.pop(0)
            cmd = build_command(exp, args, run_root)
            log_path = log_dir / f"{exp.name}.log"
            handle = open(log_path, "w", encoding="utf-8")
            handle.write(f"experiment: {exp.name}\n")
            handle.write(f"command: {' '.join(cmd)}\n")
            handle.write("=" * 80 + "\n")
            handle.flush()
            print(f"[launch] {exp.name}")
            start = time.time()
            proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            running.append({"exp": exp, "proc": proc, "log": log_path, "handle": handle, "start": start})

        time.sleep(5)
        still_running = []
        for item in running:
            rc = item["proc"].poll()
            if rc is None:
                still_running.append(item)
                continue
            item["handle"].close()
            elapsed = (time.time() - item["start"]) / 60.0
            success = rc == 0
            print(f"[done] {item['exp'].name} {'OK' if success else 'FAIL'} {elapsed:.1f} min")
            results.append(
                {
                    "name": item["exp"].name,
                    "backbone": item["exp"].backbone,
                    "dataset": item["exp"].dataset,
                    "config": item["exp"].config,
                    "success": success,
                    "returncode": rc,
                    "elapsed_minutes": round(elapsed, 2),
                    "log": str(item["log"]),
                    "skip_reason": "",
                }
            )
            dump_summary(run_root / "summary.json", results)
            dump_summary_tsv(run_root / "summary.tsv", results)
        running = still_running

    dump_summary(run_root / "summary.json", results)
    dump_summary_tsv(run_root / "summary.tsv", results)


if __name__ == "__main__":
    main()
