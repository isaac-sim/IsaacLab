* Fixed PhysX :class:`~isaaclab_isaacsim.assets.RigidObjectCollection` raising ``AttributeError`` on prim-deletion
  events, including the stage-wide event sent when the simulation closes, so its callbacks were never cleared.
  Collections now share :class:`~isaaclab.assets.AssetBase`'s deletion handling and match the deleted path against
  every member object's prim path.
