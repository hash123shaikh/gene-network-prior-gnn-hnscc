# The website

*The study as a page you can touch: <https://hash123shaikh.github.io/gene-network-prior-gnn-hnscc/>*

Choose a gene, swap its real network for a shuffled one, and see what happened to the prediction. The page only shows results that are already in [`outputs/`](../outputs/); nothing is trained in the browser, there is no server, and nothing you do leaves the page.

| File | What it holds |
|---|---|
| `index.html`, `style.css`, `theme.js` | the page, its look, light and dark |
| `steps.js`, `steps.css` | one numbered step at a time, with Back and Next; fonts and colors of the portfolio. Without JavaScript all steps are on one page |
| `app.js` | drawings, charts and texts |
| `data/study.json` | the scores of all 25 rounds, the differences with their intervals, the network swap after training, every simulation, and links and importance of the 2,000 genes; no patients |
| `data/network.json` | the 5,112 STRING links among these genes, and one shuffled copy (the one in the main README); gene numbers follow the order in `study.json` |
| `fonts/` | Source Serif 4, Source Sans 3 and Schibsted Grotesk (SIL Open Font License) |

**Look at it:** `python -m http.server 8080 --directory web`, then open <http://localhost:8080>.

**Make the data again:** `python scripts/export_web.py`. With `--network` it also rebuilds the links, which needs the downloaded data.

**Check it:** `pytest tests` compares the page's numbers with the published tables.

**Link to one gene:** add `?gene=CD8A` to the address.

Gene links: [STRING v12](https://string-db.org) (CC BY 4.0), reduced to the 2,000 genes of the models; the shuffled copy is ours. A push to `main` that changes this folder publishes it. [Back to the main page](../README.md)
