* Added the ``power_supplies`` argument of :class:`~isaaclab.actuators.newton.NewtonActuatorAdapter`, which steps
  the supplies of Newton motors, such as Newton's ``model.power_supplies``, after the actuators and restores the
  supplies of the reset environments. Before, a USD motor drawing from a power supply ran at 0 V.
* Added :attr:`~isaaclab.actuators.BamActuatorCfg.supply_resistance` and
  :attr:`~isaaclab.actuators.BamActuatorCfg.supply_resistance_range` [Ohm], the series resistance of the supply
  each BAM group draws from.
