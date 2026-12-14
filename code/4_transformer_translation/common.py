from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
DATA_DIR = ROOT / 'data'

PAD, UNK, BOS, EOS = range(4)
SPECIALS = ['<pad>', '<unk>', '<sos>', '<eos>']

SEED = 42

MAX_SEQ_LEN = 200

MODEL_CONFIG = {'h_dim': 256, 'pf_dim': 512, 'n_heads': 8, 'n_layers': 3,
                'dropout': 0.1, 'max_seq_len': MAX_SEQ_LEN}
MODEL_CONFIGS = {
    'baseline': MODEL_CONFIG,
    'regularized': {**MODEL_CONFIG, 'n_heads': 4, 'dropout': 0.2},
}
