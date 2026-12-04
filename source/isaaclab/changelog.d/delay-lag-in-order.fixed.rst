* Fixed observation delays with :attr:`~isaaclab.managers.ObservationTermCfg.delay_hold_prob` below 1.0, and
  :class:`~isaaclab.utils.DelayBuffer` with ``hold_prob`` below 1.0, returning a sample older than the previous one
  when a resampled lag jumped up. The sampled lag is now a target that the applied lag follows, growing by at most
  one per recorded sample as on an in-order sensor stream, so a rising lag repeats the previous sample and a falling
  lag skips samples.
