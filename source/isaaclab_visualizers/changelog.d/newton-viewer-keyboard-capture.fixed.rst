* Fixed the Newton visualizer's keyboard handling, which failed every frame after Newton removed
  ``ViewerGui.is_keyboard_capturing``; it now reads ``ViewerGui.ui.is_capturing_keyboard()``.
