* Fixed repeated references to a frozen dataclass or container retaining unwrapped callable strings
  during configuration construction. References now reuse the transformed value within the same declaring module context.
