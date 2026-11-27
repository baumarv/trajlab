# trajlab.config

The configuration of the processing chain. A configuration is built from three kinds of files that ship with the
package:

- a **preset** (`presets/*.yaml`) describes a kind of recording, for example a drone looking straight down
  (`drone_topdown`) or a camera at the roadside (`roadside_camera`);
- a **site file** (`sites/*.yaml`) describes one road: the number of main lanes and the zones of ramps and auxiliary
  lanes;
- a **dataset file** (`datasets/*.yaml`) names the reader of a dataset and where its data are found.

Most users only call `load_preset`. This loads a preset, adds the site settings and changes one option, here the
alignment to the road edge:

```python
import trajlab

config = trajlab.load_preset("drone_topdown", site={"lanes": {"n_main_lanes": 3}}, alignment={"enabled": False})
```

The contents:

- `PipelineConfig` and its sections, one per processing step (for example `KinematicsConfig`, `LanesConfig`,
  `StitchingConfig`).
- `load_preset`, `list_presets`, `preset_dict`: the presets.
- `load_site`, `list_sites`, `site_pipeline_config`: the site files.
- `load_dataset`, `list_datasets`: the dataset files.

Docs: [Configuration](../../../docs/configuration.md),
[Adapting the configuration to a dataset](../../../docs/adapting_configuration.md), [API](../../../docs/api/config.md).
