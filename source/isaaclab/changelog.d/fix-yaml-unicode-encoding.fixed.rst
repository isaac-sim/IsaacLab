* **Breaking:** Fixed YAML loading to detect UTF-8 and BOM-marked UTF-16 streams and saving to use UTF-8,
  independently of the system encoding. Convert legacy locale-encoded YAML files to UTF-8 before loading.
