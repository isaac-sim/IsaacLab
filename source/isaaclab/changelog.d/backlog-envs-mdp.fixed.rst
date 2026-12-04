* Fixed joint position and velocity actions keeping a stale default offset after reset events changed
  the asset's default joint state. The offset of the reset environments now reloads on reset.
* Fixed :class:`~isaaclab.envs.mdp.modify_env_param` and :class:`~isaaclab.envs.mdp.modify_term_cfg` raising an
  error for an address that ends at an indexed element, such as ``"commands.base_velocity.ranges.lin_vel_x[1]"``.
  Setting an element of a tuple now replaces the tuple on its owner.
* Simplified curriculum address ownership: parse paths once and resolve current values directly, without
  cached accessor closures or destructor cleanup. Manager shorthand is translated before initialization.
