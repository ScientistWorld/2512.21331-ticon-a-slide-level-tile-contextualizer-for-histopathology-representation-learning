import argparse
import numpy as np
p = argparse.ArgumentParser(); p.add_argument("--data"); a = p.parse_args()
d = dict(np.load(a.data))
d["labels"] = np.zeros_like(d["labels"])
np.savez_compressed(a.data, **d)
print("labels overwritten with 0 in", a.data)
