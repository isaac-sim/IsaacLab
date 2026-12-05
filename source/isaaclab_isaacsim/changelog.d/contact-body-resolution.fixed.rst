* **Breaking:** Resolved contact filter regexes to rigid bodies and static colliders before native
  view creation. Multi-body expressions now create one column per body; use explicit descendant
  regexes for containers and ``{ENV_REGEX_NS}`` for environments. Invalid targets fail initialization.
* Reduced cloned contact sensor initialization work by expanding sensor paths from the clone plan
  before native view creation, including filtered sensors, while preserving USD environment order.
