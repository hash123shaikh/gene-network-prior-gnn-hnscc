# Pictures of the main README

| File | What it shows |
|---|---|
| `opening-*.svg` | From the tumour to the question of the study, with free medical drawings ([credits](drawings/)) |
| `one-gene-*.svg` | The gene KRT14 with its 12 partners in STRING, and with 12 random partners in a shuffled copy |
| `patient-flow-*.svg` | From 566 samples to 519 patients, and how they were split |
| `workflow-*.svg` | The whole study: data, three versions of every graph model, and the seven questions |

Each picture has a `light` and a `dark` version; GitHub shows the one that fits your settings.

`python docs/images/draw_figures.py` draws them from `tables/`, `outputs/` and `figure_data.json`, so no result is typed
by hand. `prepare_figure_data.py` writes `figure_data.json` from the downloaded data. Gene links: STRING v12 (CC BY 4.0).

The figures of the study itself are in [`../../figures/`](../../figures/). [Back to the main page](../../README.md)
