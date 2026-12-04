* Fixed heap corruption when lxml was first imported after Kit started, which crashed Kit XR teleoperation
  of GR1T2 hand retargeting on Isaac Sim 6.3. ``KitLauncher`` now imports ``lxml.etree`` before Kit
  starts, so lxml keeps its own libxml2 instead of binding to the copy ``omni.kit.asset_converter`` loads
  globally.
