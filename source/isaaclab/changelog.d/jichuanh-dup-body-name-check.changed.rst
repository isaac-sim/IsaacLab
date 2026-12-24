* **Breaking:** Allowed repeated articulation body names and exposed their asset-relative paths through
  ``body_paths``. Replaced generated OVPhysX suffixes in public selectors with authored names. Use
  ``find_body("./gripper/base_link")`` for one link or ``find_bodies("base_link")`` for all matches.
  Use paths for ambiguous entries in ``body_ordering``.
