* **Breaking:** Changed :class:`~isaaclab_ov.assets.Articulation` to reject at initialization a joint with degrees of
  freedom that attaches a body to the world, such as a cart's slider, as OVPhysX drops them. Fix an anchor body to the
  world and connect the base to it through that joint, as the cartpole does with its rail.
