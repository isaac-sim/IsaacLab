* **Breaking:** Resolved contact filter regexes against complete physical-body paths before creating
  PhysX views. Each unique body expression now contributes one column. Container-only and unmatched
  filters raise during initialization; use ``/World/Robot/.*`` for descendants and ``{ENV_REGEX_NS}``
  instead of native ``env_*`` globs. Explicit environment selectors remain explicit.
