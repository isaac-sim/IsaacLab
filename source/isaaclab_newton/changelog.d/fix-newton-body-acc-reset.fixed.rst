* Fixed acceleration spikes after state writes to articulations, rigid objects and collections. Newton now measures
  velocity changes from the written state, including after mid-episode velocity pushes. To include a prescribed
  velocity jump, difference the velocities across the write and divide by the elapsed time.
