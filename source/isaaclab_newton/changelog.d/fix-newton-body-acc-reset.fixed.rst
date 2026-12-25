* Fixed the first body accelerations after a state write, such as an environment reset, for Newton articulations, rigid
  objects and rigid object collections. ``body_com_acc_w`` and the properties derived from it also contained the velocity
  jump of the write, so the first step of an episode could report the velocity of the previous episode as acceleration.
