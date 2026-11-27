# trajlab.visualization

Plots of the output of the processing chain. They need matplotlib, which the package alone does not install:
install it with `pip install ".[viz]"`, or `pip install ".[plots]"` for the paper figures.

- `lateral_density`, `occupancy_profile` (`visualization.plots.sites`): the lateral positions along the road at a
  site; the quickstart draws `lateral_density`.
- `use_style`, `new_axes` (`visualization.style`): the plots use a plain default style. `use_style` registers a
  function of your own that is applied to every new figure, for example the style of a journal.

Docs: [API](../../../docs/api/visualization.md).
