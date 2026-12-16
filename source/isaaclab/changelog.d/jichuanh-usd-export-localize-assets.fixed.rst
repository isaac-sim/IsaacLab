* Fixed the USD export on Windows failing with ``Paths don't have the same drive`` when an asset is on another drive
  than the temporary directory.
* Fixed the USD export failing when a local USD layer the scene spawned references remote assets; the export
  references that layer instead of its temporary rewritten copy.
