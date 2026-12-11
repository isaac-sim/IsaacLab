* Hid Newton's texture fallback warnings from task logs. Newton renders without these textures, so the warnings for
  metallic and roughness texture inputs, colliders without matching UVs, and UDIM textures that Kit's asset resolver
  percent-encodes are not actionable. Other texture load failures still warn.
