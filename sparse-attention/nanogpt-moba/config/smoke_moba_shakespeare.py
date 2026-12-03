# Small MoBA run that finishes in minutes on a laptop (Apple GPU or CPU).
# python data/shakespeare_char/prepare.py
# python train.py config/smoke_moba_shakespeare.py            # MoBA
# python train.py config/smoke_moba_shakespeare.py --attn=dense --out_dir=out-smoke-dense
exec(open('config/train_shakespeare_char.py').read())

out_dir = 'out-smoke-moba'
device = 'mps'  # 'cpu' if no Apple GPU
compile = False
dtype = 'float32'

block_size = 1024
batch_size = 8
n_layer = 4
n_head = 4
n_embd = 256
dropout = 0.0  # MoBA has no attention dropout
max_iters = 500
lr_decay_iters = 500
eval_interval = 100
eval_iters = 20
log_interval = 20

pos_emb = 'rope'
attn = 'moba'
moba_block_size = 64
moba_gating = 'tile'  # 'token' is the paper's gate but runs near-dense in the flex kernel
moba_topk = 4  # 256 of 1,024 tokens
