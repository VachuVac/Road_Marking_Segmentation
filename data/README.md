# data

| Path | Contents |
|---|---|
| `raw/` | The source dataset, received 2026-11-18: 48 batches, 1227 images. Treat it as **read-only** |
| `splits/` | Train, val and test lists, split by scene. Regenerate with `python src/make_splits.py` (defaults: 300 m, 3 days, seed 2026). See [../docs/02_data.md](../docs/02_data.md#splits) |

Full description, class definition and split rules: [../docs/02_data.md](../docs/02_data.md).
