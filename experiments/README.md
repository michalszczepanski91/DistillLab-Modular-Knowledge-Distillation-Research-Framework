# experiments/

Run outputs. They are git-ignored, except this file. Each run lives in `<experiment.name>/<run_id>/`, which is never
overwritten. The directory layout is documented in `distilllab/tracking/run.py`. Directories starting with `_`
hold auxiliary outputs:

- `_reference/`: standalone evaluations (for example, the reference accuracy of the restricted teacher)
- `_timing/`: timing probes used to size campaigns (not results)
- `_campaigns/`: campaign launcher logs
- `_aggregates/`: tables and figures from `scripts/aggregate.py`
