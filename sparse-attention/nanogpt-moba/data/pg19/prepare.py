"""
Prepare PG-19 (public-domain books, about 69K words each) for long-context training.
Short web documents can't teach a model to use 16K+ tokens of context. Whole books can.

    python data/pg19/prepare.py --shards 2     # about 2/23 of the train set, quick start
    python data/pg19/prepare.py --shards 23    # the full train set

Writes train.bin and val.bin as uint16 GPT-2 tokens, each book followed by <|endoftext|>.
Source: https://huggingface.co/datasets/emozilla/pg19 (parquet copy of deepmind/pg19).
"""
import argparse
import os

import numpy as np
import tiktoken
from datasets import load_dataset
from huggingface_hub import HfApi
from tqdm import tqdm

REPO = "emozilla/pg19"

parser = argparse.ArgumentParser()
parser.add_argument("--shards", type=int, default=2, help="train parquet shards to use (1-23)")
parser.add_argument("--num_proc", type=int, default=max(1, (os.cpu_count() or 2) // 2))
args = parser.parse_args()

files = sorted(HfApi().list_repo_files(REPO, repo_type="dataset"))
train_files = [f for f in files if f.startswith("data/train-")][: args.shards]
val_files = [f for f in files if f.startswith("data/validation-")]
print(f"train shards: {len(train_files)}, val shards: {len(val_files)}")

ds = load_dataset(REPO, data_files={"train": train_files, "val": val_files})
enc = tiktoken.get_encoding("gpt2")


def process(example):
    ids = enc.encode_ordinary(example["text"])
    ids.append(enc.eot_token)
    return {"ids": ids, "len": len(ids)}


tokenized = ds.map(process, remove_columns=ds["train"].column_names, desc="tokenizing", num_proc=args.num_proc)

out_dir = os.path.dirname(__file__)
for split, dset in tokenized.items():
    arr_len = int(np.sum(dset["len"], dtype=np.uint64))
    path = os.path.join(out_dir, f"{split}.bin")
    arr = np.memmap(path, dtype=np.uint16, mode="w+", shape=(arr_len,))
    idx = 0
    for batch_idx in tqdm(range(min(64, len(dset))), desc=f"writing {path}"):
        batch = dset.shard(num_shards=min(64, len(dset)), index=batch_idx, contiguous=True).with_format("numpy")
        chunk = np.concatenate(batch["ids"])
        arr[idx: idx + len(chunk)] = chunk
        idx += len(chunk)
    arr.flush()
    print(f"{split}: {len(dset)} books, {arr_len:,} tokens")
