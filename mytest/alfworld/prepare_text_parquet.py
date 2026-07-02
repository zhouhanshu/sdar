#!/usr/bin/env python3
"""Generate the minimal text parquet files used by verl-agent env rollouts."""

import argparse
from pathlib import Path

from datasets import Dataset


def build_records(size: int, split: str) -> list[dict]:
    return [
        {
            "data_source": "text",
            "prompt": [{"role": "user", "content": ""}],
            "ability": "agent",
            "extra_info": {"split": split, "index": idx},
        }
        for idx in range(size)
    ]


def write_parquet(path: Path, size: int, split: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(build_records(size, split)).to_parquet(str(path))
    print(f"wrote {size} {split} rows to {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="/mnt/afs/zhouhanshu/data/verl-agent")
    parser.add_argument("--train_data_size", default=16, type=int)
    parser.add_argument("--val_data_size", default=128, type=int)
    args = parser.parse_args()

    text_dir = Path(args.local_dir).expanduser() / "text"
    write_parquet(text_dir / "train.parquet", args.train_data_size, "train")
    write_parquet(text_dir / "test.parquet", args.val_data_size, "test")


if __name__ == "__main__":
    main()
