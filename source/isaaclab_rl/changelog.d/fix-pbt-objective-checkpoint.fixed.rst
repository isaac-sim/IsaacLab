* Fixed PBT checkpoint exchange by storing tensor and NumPy scalar objectives as Python numbers and retrying
  complete metadata reads through the shared YAML I/O. Existing Python integer scores retain their exact values.
