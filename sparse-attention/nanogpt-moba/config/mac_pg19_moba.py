# Mac-sized MoBA run on PG-19 (Apple GPU, no CUDA). Pair with config/mac_pg19_dense.py.
# A smaller model than GPT-2 small, and 8K context, the longest at which dense attention
# still trains on an M-series GPU. Uses 'gather', the MoBA path that runs sparse on MPS.
#   python data/pg19/prepare.py --shards 1
#   python train.py config/mac_pg19_moba.py
#   python train.py config/mac_pg19_moba.py --block_size=32768 --out_dir=out-mac-moba-32k   # dense can't do this

out_dir = 'out-mac-moba'
dataset = 'pg19'
device = 'mps'
compile = False
dtype = 'float32'
wandb_log = False

block_size = 8192
batch_size = 1
gradient_accumulation_steps = 8  # 8 x 8K = 65K tokens per step

n_layer = 6
n_head = 6
n_embd = 384  # 64 per head, as in GPT-2
dropout = 0.0
bias = False

pos_emb = 'rope'
attn = 'moba'
moba_block_size = 64
moba_gating = 'tile'
moba_topk = 8  # reads up to 512 tokens per query, 1/16 of 8K

max_iters = 1500  # ~98M tokens, under one PG-19 shard
lr_decay_iters = 1500
warmup_iters = 50
eval_interval = 250
eval_iters = 20
log_interval = 10
learning_rate = 1e-3
min_lr = 1e-4
weight_decay = 1e-1
