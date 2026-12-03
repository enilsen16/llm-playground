# GPT-2 small (124M) with MoBA sparse attention, 16K context, on PG-19 books.
# Pair with config/train_pg19_dense.py: same model, data and budget, only attention differs.
# 8 GPUs: torchrun --standalone --nproc_per_node=8 train.py config/train_pg19_moba.py
# 1 GPU:  python train.py config/train_pg19_moba.py --gradient_accumulation_steps=32

out_dir = 'out-pg19-moba'
wandb_log = False
wandb_project = 'nanogpt-moba'
wandb_run_name = 'pg19-moba-16k'

dataset = 'pg19'
block_size = 16384
batch_size = 1
gradient_accumulation_steps = 4 * 8  # 32 x 16K = ~524K tokens per step

pos_emb = 'rope'
attn = 'moba'
moba_block_size = 64
moba_gating = 'tile'  # 'token' is the paper's gate but runs near-dense in the flex kernel
moba_topk = 16  # reads up to 16 x 64 = 1,024 tokens per query, about 6% of 16K

max_iters = 2000  # ~1.05B tokens; data/pg19/prepare.py --shards 9 gives ~1.1B (126M per shard)
lr_decay_iters = 2000
warmup_iters = 100
eval_interval = 250
eval_iters = 50
log_interval = 10
learning_rate = 6e-4
min_lr = 6e-5
weight_decay = 1e-1
