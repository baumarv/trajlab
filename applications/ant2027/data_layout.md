# Data layout (ANT 2027)

The data are drone recordings at two German freeway sites (not public). Their use is subject to the data owners'
terms; the recordings, their reader and the name mapping of the reproduction (`inputs/private/`) are available on
request.

```
<data-root>/                       # --data-root or TRAJLAB_DATA_ROOT
  raw/site1/...                    # campaign folders of site 1 (campaigns 1a and 1b, 7 recordings each)
  raw/site2/...                    # campaign folder of site 2 (campaign 2, 8 recordings; 29.97 Hz)
  cache/ant2027/                   # written by the reproduction (several GB)
```

Instead of the layout above, `--site1` / `--site2` (or `TRAJLAB_SITE1_RAW_DIR` / `TRAJLAB_SITE2_RAW_DIR`) may point at
any folders that hold the campaign folders. The campaign folders and files behind the keys of the reproduction
(campaigns `site1a`, `site1b`, `site2`; recordings `<campaign>_r01`, `_r02`, ...) are listed in the private name mapping
`inputs/private/site_names.json`.

| dataset | needed for | variable | provider / source | licence |
|---|---|---|---|---|
| drone recordings, sites 1 and 2 | everything | `TRAJLAB_SITE1_RAW_DIR`, `TRAJLAB_SITE2_RAW_DIR` | on request (contact the authors) | not public, not distributed |
| highD | text numbers (Section 5) | `TRAJLAB_HIGHD_ZIP` (`highd-dataset-v1.0.zip`) | ika, RWTH Aachen (levelxdata.com) | non-commercial, no redistribution |
| exiD v2.1 | text numbers (ground truth) | `TRAJLAB_EXID_DIR` (root or its `data/` folder) | ika (levelxdata.com) | non-commercial, no redistribution |
| NGSIM I-80 / US-101 | text numbers (ground truth) | `TRAJLAB_NGSIM_DIR` (`i-80/data/...`, `us-101/data/...`) | US DOT (data.transportation.gov) | public |

The highD reference curves of Figure 2 come as aggregates in `inputs/`; highD itself is only needed for the text
numbers.
