* Fixed the yaw action of ``IsaacContrib-Factory-NutThread-Direct``. The mapping to the one-sided rotation range was
  written back into the action buffer on every physics step, so the commanded rotation hardly depended on the policy.
  Policies trained with the previous behavior should be retrained.
