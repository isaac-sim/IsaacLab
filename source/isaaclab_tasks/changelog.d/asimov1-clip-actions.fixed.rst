* Fixed ``IsaacContrib-Velocity-Rough-Asimov1`` training diverging to NaN late in training by clipping the
  policy's actions to ``±20``: the policy observes its own last action, which could otherwise grow without bound.
