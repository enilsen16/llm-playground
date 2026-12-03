# Sliding-window baseline for config/mac_pg19_moba.py. Same model, data, kernel and budget:
# each 64-token block reads itself and the 7 blocks just before it (512 tokens), instead
# of the 7 earlier blocks that MoBA picks. The gap to MoBA is what the picking adds.
exec(open('config/mac_pg19_moba.py').read())

out_dir = 'out-mac-window'
moba_gating = 'recent'
