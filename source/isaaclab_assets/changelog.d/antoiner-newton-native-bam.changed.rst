* Changed the MicroDuck servos' supply sag to a supply resistance range of ``(0, 0.2 * kt)`` [Ohm], the former sag
  gain range of ``(0, 0.2)`` [V/(N.m)] times the XL330 torque constant, and dropped its 6 V supply floor, which
  Newton's DC source does not model.
