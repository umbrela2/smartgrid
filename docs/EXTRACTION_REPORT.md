# Extraction Report

Date: 2026-11-28
Package: `Agent_C_GitHub.zip`

## Build 1 - initial package verification

- ZIP path: `Agent_C_GitHub.zip` (next to the project folder)
- ZIP size: 283022 bytes
- ZIP SHA-256: `D8E4232A2409CFB5F7E3533753E84EB1DDAB7AFCDB35BCBC6D9E7D649FEF02FF`
- Build time: 2026-11-28 10:48:40
- Packaged files: 35
- Top-level folder inside the ZIP: `Agent_C_GitHub/`

Excluded from the package:
- `.venv/`
- `.pytest_cache/`
- all `__pycache__/` directories and `.pyc` files
- `.env`
- `.env.example`
- the ZIP itself

### Fresh extraction

The ZIP was extracted into a new temporary directory:

```
<fresh-temp-dir>
```

The extracted project root was:

```
<fresh-temp-dir>\Agent_C_GitHub
```

Checks on the extracted tree:

```
project_exists=True
venv_exists=False
pytest_cache_exists=False
env_exists=False
env_example_exists=False
pycache_count=0
file_count=35
```

### Tests from the extracted directory

Command (using the already-installed test environment, with the extracted
project as the working directory):

```powershell
python -m pytest -q
```

Result:

```
..............................................                           [100%]
46 passed in 21.83s
```

### Evaluation from the extracted directory

Command:

```powershell
python -m src.evaluate_c
```

Result: identical to the pre-change baseline:

```
 PV units/household  peak cut % (B forecast)  peak cut % (perfect PV)  cost change %  PV self-use pts
                0.0                    11.17                    11.17          -7.71             0.00
                3.0                    11.87                    11.88          -8.52             0.39
                6.0                    12.12                    12.12          -8.80             2.54
               10.0                    12.26                    12.29          -8.93             3.49
```

The evaluation wrote `data/processed/sim_results.csv` inside the extracted copy
only. The source project was not modified by this extraction test.

### Preserved asset hashes in the extracted copy

| Asset | SHA-256 |
|---|---|
| `data/processed/pred_consumption.csv` | `F5ACDB50A0B89919655F9CB769B39CF3D5DE43EE1FF14FBE8C31040D09C236E9` |
| `data/processed/pred_pv.csv` | `F84B39552E74AF89BC9DC4F2E2C8A4B52F4987FC056DE7D3F54F4FC357F39465` |
| `models/pricing_agent.joblib` | `516EFCDD4709B20480DDE51C4506A7BA36CDB34252B43B71BC3ABDFFC26D4B89` |

These match the source project and the pre-change baseline.

## Final delivered package

After this report and `docs/FILE_MANIFEST.md` were added, the ZIP was rebuilt to
include them. The rebuilt ZIP contains 37 files (the 35 files verified above,
this report, and the file manifest).

The rebuilt ZIP was extracted into a fresh temporary directory and the full test
suite was run again. Result: **46 passed**. The rebuilt ZIP was also checked for
excluded files (`.venv`, `.pytest_cache`, `__pycache__`, `.env`,
`.env.example`) and none were present.

The application code, both Agent A/B CSV inputs and the pricing model are
unchanged between build 1 and the delivered ZIP. The changes since build 1 are
documentation files and the removal of the unused `matplotlib` requirement. The final ZIP is delivered as:

```
Agent_C_GitHub.zip
```
