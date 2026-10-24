# s08b_merge (stage 8b)

Merges several finished `s08_materialize` outputs into one train / val / test tree of hardlinks, with a `dataset` column in `materialized_index.csv` and the s08 leakage checks run on the union.

```bash
python -m ml.data_cleaning.s08b_merge \
    --source uclm=ml/datasets/processed/uclm_v1 \
    --source mock_attack=ml/datasets/mock_attack/processed/mock_attack_v1 \
    --output ml/datasets/processed/merged_v1
python -m ml.data_cleaning.s10_export --dataset ml/datasets/processed/merged_v1 \
    --card-config ml/data_cleaning/s10_export/config/merged_card.json \
    --quality-dir uclm=ml/datasets/reports/v1 \
    --quality-dir mock_attack=ml/datasets/mock_attack/reports/v1
```

Inputs, checks, output and exit codes: see the `s08b_merge/` section of [../README.md](../README.md) and `python -m ml.data_cleaning.s08b_merge --help`.
