#!/usr/bin/env python3

import argparse
import os
import copy
from datetime import timedelta
from typing import Tuple
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


class Linear:
    def __init__(self):
        self.weight = torch.empty(4, 4)
        self.bias = torch.empty(4)

    def init_from(self, weight: torch.Tensor, bias: torch.Tensor):
        self.weight = weight.clone()
        self.bias = bias.clone()

    def forward(self, x: torch.Tensor):
        # torch.nn.functional.linear(x, weight, bias)
        return x @ self.weight.T + self.bias


@dataclass(frozen=True)
class DistributedInfo:
    rank: int
    size: int


class TorchDistributed:
    @classmethod
    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        tp_size = dist.get_world_size()
        if tp_size == 1:
            return x
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        return x

    @classmethod
    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        tp_size = dist.get_world_size()
        if tp_size == 1:
            return x
        shards = [torch.empty_like(x) for _ in range(tp_size)]
        dist.all_gather(shards, x.contiguous())
        return torch.cat(shards, dim=-1)


class Executor:
    def __init__(self, tp_info: DistributedInfo):
        self.tp_info = tp_info
        self.linear = Linear()
        self.device = torch.device(f"cuda:{tp_info.rank}")
        torch.cuda.set_device(self.device)
        torch.manual_seed(42)
        torch.distributed.init_process_group(
            backend="nccl",
            rank=self.tp_info.rank,
            world_size=self.tp_info.size,
            timeout=timedelta(seconds=60),
            init_method="tcp://127.0.0.1:2334",
        )
        self.tp_cpu_group = torch.distributed.new_group(backend="gloo")

    def load_checkpoint(self, args, weight: torch.Tensor, bias: torch.Tensor):
        if args.mode == "column":
            self.linear.init_from(
                weight.chunk(self.tp_info.size, dim=0)[self.tp_info.rank].to(
                    self.device
                ),
                bias.chunk(self.tp_info.size, dim=0)[self.tp_info.rank].to(
                    self.device
                )
            )
        elif args.mode == "row":
            self.linear.init_from(
                weight.chunk(self.tp_info.size, dim=1)[self.tp_info.rank].to(
                    self.device
                ),
                bias.to(self.device)
            )
        elif args.mode == "none":
            self.linear.init_from(weight.to(self.device), bias.to(self.device))

    def sync_all_rank(self):
        self.tp_cpu_group.barrier().wait()

    def forward(self, x: torch.Tensor, args):
        x = x.to(self.device)
        if args.mode == "row":
            x = x.chunk(self.tp_info.size, dim=-1)[self.tp_info.rank]
            # Sum partial products before adding the replicated bias once.
            y = x @ self.linear.weight.T
            return TorchDistributed.all_reduce(y) + self.linear.bias

        y = self.linear.forward(x)
        if args.mode == "column":
            y = TorchDistributed.all_gather(y)
            return y
        elif args.mode == "none":
            return y
        else:
            return y


def run(rank, args, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
    try:
        with torch.device("meta"):
            executor = Executor(DistributedInfo(rank, args.tp_size))
        executor.load_checkpoint(args, weight, bias)
        executor.sync_all_rank()

        y = executor.forward(x, args)
        print(f"rank[{rank}]: {y}")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_executor(args):
    x, weight, bias = create_data(torch.device("cpu"))
    # spawn joins all workers and propagates failures to the parent process.
    mp.spawn(run, args=(args, x, weight, bias), nprocs=args.tp_size, join=True)


def create_data(device) -> Tuple[torch.Tensor]:
    """Create deterministic inputs shared by all modes."""
    x = torch.tensor(
        [
            [1, 2, 3, 4],
            [2, 0, 1, -1],
        ],
        dtype=torch.float32,
        device=device,
    )

    # W is [out_features, in_features].
    w = torch.tensor(
        [
            [1, 5, 9, 13],
            [2, 6, 10, 14],
            [3, 7, 11, 15],
            [4, 8, 12, 16],
        ],
        dtype=torch.float32,
        device=device,
    )

    b = torch.tensor(
        [10, 20, 30, 40],
        dtype=torch.float32,
        device=device,
    )

    return x, w, b


def parse_args():
    parser = argparse.ArgumentParser(description="Tensor Parallel Example.")

    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument(
        "--mode", choices=["none", "row", "column"], type=str, default="none"
    )

    return parser.parse_args()


def main():
    args = parse_args()
    run_executor(args)


if __name__ == "__main__":
    main()
