* Added physics-step sampling callbacks so accumulating sensors could observe intermediate states independently
  of data reads. Cameras exposed weak pose sources for shared captures without retaining their sensor instances.
  Scene updates advanced sensor clocks without overriding the configured publication periods.
