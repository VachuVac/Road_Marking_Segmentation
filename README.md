# AI_FINAL: VDZ (road marking) segmentation

Binary segmentation of horizontal road markings (VDZ) in individual drone photos of accident sites (orthophotos are out of scope).

## Layout

| Path | Contents |
|---|---|
| `before_our_work/` | Previous attempt, frozen. Read it, but don't edit it. See [review](docs/00_previous_work_review.md) |
| `docs/` | Goals, data, models, evaluation, decisions |
| `data/` | Our datasets and splits (or pointers to them) |
| `src/` | Our code |
| `models/` | Our checkpoints, each with a metadata file |
| `experiments/` | One folder per experiment, each with its own `README.md` from the template |

## Reminders / open items

- [x] ~~Provide the updated version of the dataset~~. Done 2026-11-18:
  `data/raw/`, 48 batches, 1227 images.
- [x] ~~Split the dataset into train, validation and test~~. Done
  2026-11-18: by place (GPS within 300 m). Multi-visit places are in
  train. 861 / 182 / 184 images, in
  `data/splits/`. See [docs/02_data.md](docs/02_data.md#splits).

- [x] ~~Pictogram review~~. Done and merged 2026-11-30 (13 066 `road_marking`).
- [x] ~~Review the split~~. 2026-11-30: kept as of 11-18 and frozen (see
  `docs/decisions.md`).
- [ ] **For later. Owner: get the clustering code** (OPJAK_VZ3_APP) from
  Pavel Vrtal in person. The message is ready in
  [docs/clustering_code_request.md](docs/clustering_code_request.md).
  If it hasn't arrived, raise it again.
- [x] ~~Re-check the flagged labels~~. Done 2026-11-19: all re-checked, and
  yellow curb paint is now `road_marking`.

- [x] ~~Provide the previous author's final submitted article~~. Done
  2026-11-18: `docs/previous_author/8_FINAL.docx`, written up in
  [article_final.md](docs/previous_author/article_final.md).

## Docs

- **[STATUS: everything established so far](docs/STATUS.md)**. Start here.
- **[CLAUDE.md](CLAUDE.md)**: instructions for an agent, e.g. a new Claude Code session on the server.
- **[Server setup](docs/SERVER_SETUP.md)**: gates, transfer, environment, commands, experiment plan.
- [Overnight work plan and log](docs/worklog/OVERNIGHT_PLAN.md)
- [00 Previous work review](docs/00_previous_work_review.md)
- [Previous author's article and test reports](docs/previous_author/README.md)
- [01 Goals](docs/01_goals.md)
- [02 Data](docs/02_data.md)
- [03 Models](docs/03_models.md)
- [04 Evaluation](docs/04_evaluation.md)
- [Decisions log](docs/decisions.md)
- Research notes:
  - [dataset splits](docs/research/dataset_splits.md)
  - [augmentation for road markings](docs/research/data_augmentation.md)
  - [general image augmentation](docs/research/image_augmentation_general.md)
  - **[augmentation report](docs/research/reports/Augmentation%20combinations%20and%20split%20handling.md)**:
    the pipeline to use, which augmentations combine, and split handling
  - **[model candidates report](docs/research/reports/Road%20marking%20segmentation%20model%20candidates.md)**,
    with source notes in `docs/research/models/` and `docs/research/research_notes/`
- [Experiment template](experiments/_TEMPLATE.md)
