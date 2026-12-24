* Fixed ``replay_demos --validate_states`` skipping cables, deformable objects, and rigid object collections.
  If a recorded step omits one of these asset types present in the scene, validation reports the missing
  type and continues checking the other objects. Record the demonstration again to validate the missing data.
