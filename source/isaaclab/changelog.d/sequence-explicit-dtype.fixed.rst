* Fixed precision loss when converting mixed Python sequences to an explicit integer dtype.
  Sequence and scalar conversion now follows PyTorch construction rules directly, including
  rejecting overflowing integers and unsupported scalar element types instead of converting through NumPy.
