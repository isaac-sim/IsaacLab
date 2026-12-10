* Fixed interactive pick-and-place launch commands to include the teleoperation extra.
* Fixed demo and example install hints and gallery commands, which used ``uvx`` without the package index and
  dependency overrides that Isaac Sim and Isaac Capture need. Hints now name the extras to install, and the gallery
  builds ``uv run`` commands, which take those settings from the checkout.
