import argparse, json
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--scores"); p.add_argument("--keep", nargs="+"); a = p.parse_args()
path = Path(a.scores)
s = json.loads(path.read_text())
for e, payload in s["experiments"].items():
    payload["results"] = {k: v for k, v in payload["results"].items() if k in a.keep}
path.write_text(json.dumps(s, indent=2) + "\n")
print("kept", a.keep)
