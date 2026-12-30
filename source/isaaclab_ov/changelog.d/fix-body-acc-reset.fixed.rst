* Fixed acceleration spikes after velocity writes. OVPhysX reports the last solver acceleration until the next
  physics step. To include a prescribed velocity jump, difference velocities across the write and divide by elapsed time.
  Read ``body_com_acc_w`` again after stepping to refresh a previously returned view.
* Fixed body ordering in rigid object collections when the body count matches a tensor's component count.
  Partial state writes now preserve the other bodies in each selected environment.
