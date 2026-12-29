# Scripts

`download_data.sh` downloads every public input file (about 2 GB) into `data/raw/` and checks each one against
`data/raw/SHA256SUMS`. Run it once before `bash run_study.sh`.

`export_web.py` collects the results that the [website](../web/) shows, from `outputs/`. It trains nothing.
