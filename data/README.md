# Instances

The benchmark instances are distributed in a separate repository:

```
https://github.com/liruxru/EMA-FJSP-Dataset
```

Clone it next to this repository:

```bash
git clone https://github.com/liruxru/EMA-FJSP-Dataset.git
mkdir -p data
ln -s ../../EMA-FJSP-Dataset/instances data/instances   # Windows: mklink /D data\instances ..\..\EMA-FJSP-Dataset\instances
```

## Expected layout

```
data/instances/
├── MK01-L.json
├── MK01-L.witness.json
├── MK01-M.json
├── MK01-M.witness.json
├── ...
└── MK10-H.witness.json
```

## Contents

The dataset covers ten benchmark structures (MK01 to MK10) at three tool-availability
levels L, M and H, giving 30 instances. The levels differ in the number of tools available
and therefore in how strongly the tool-life constraints bind.

Every instance is paired with a witness schedule used by the random-initialisation
variant as a feasibility fallback. The schema of both file types is documented in
[`docs/INSTANCES.md`](../docs/INSTANCES.md).

## Integrity

The dataset repository also ships `HASHES.json` with the SHA-256 digest of every instance
file. Verify before running experiments:

```bash
python - <<'PY'
import hashlib, json, pathlib
root = pathlib.Path("data/instances")
hashes = json.loads((root / "HASHES.json").read_text())
for name, digest in hashes.items():
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    assert actual == digest, name
print("all instances verified")
PY
```
