* Fixed cloned deformable state and material bindings to follow clone-plan environment order,
  preventing reads, indexed writes, and resets from targeting another environment once indices
  reach two digits. Removed redundant path remapping from deformable geometry publication.
