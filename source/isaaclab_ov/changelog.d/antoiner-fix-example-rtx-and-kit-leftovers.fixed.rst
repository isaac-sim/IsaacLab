* Fixed the OVRTX renderer hanging on the first frame when dense debug markers, such as ray-caster hits, are
  visible. Marker instances were authored one prim at a time, which recomposed the stage on every prim; they are
  now written in one USD change block.
