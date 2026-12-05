* **Breaking:** Resolved contact filter regexes to rigid bodies and static colliders before native
  binding, sharing discovery with Isaac Sim PhysX. Multi-body expressions now create one column per
  body; use explicit descendant regexes for containers and ``{ENV_REGEX_NS}`` for environments.
  Unmatched or nonphysical filters now fail initialization instead of silently reporting zero forces.
