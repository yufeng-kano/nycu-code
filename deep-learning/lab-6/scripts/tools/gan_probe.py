"""Short fine-tuning probes from decoder 002: does the adversarial term help once the discriminator is warmed up?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.decoder import DecoderConfig, train_decoder

common: dict = dict(
    init_run="002-decoder-l1-perc",
    epochs=40,
    gan_start_epoch=10,
    discriminator_warmup_epochs=10,
    warmup_epochs=0,
    lr=5e-5,
    min_lr=1e-5,
    eval_every=10,
)
for name, extra in (
    ("zz-probe-control", dict(gan_weight=0.0)),
    ("zz-probe-gan075", dict(gan_weight=0.75)),
    ("zz-probe-gan010", dict(gan_weight=0.1)),
):
    train_decoder(config=DecoderConfig(**common, **extra), run_name=name)
