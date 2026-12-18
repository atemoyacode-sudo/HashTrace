"""Local data roots and reproducible checks; never write into upstream sources."""
from pathlib import Path
import os
HERE=Path(__file__).resolve().parent
ROOT=Path(os.getenv("BOXES_PROTO",str(HERE.parent/"boxes_proto")))
DATA=ROOT/'data_v4'
SPEED=HERE.parent/'global_use/routing_probe/speed'
MASK=SPEED/'experts/masks.npz'
