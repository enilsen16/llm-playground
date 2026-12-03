# Dense-attention baseline for config/train_pg19_moba.py. Same model, data and budget.
exec(open('config/train_pg19_moba.py').read())

out_dir = 'out-pg19-dense'
wandb_run_name = 'pg19-dense-16k'
attn = 'dense'
