* Switched the Ant and Kinova Jaco2 N7 and N6 configurations to Isaac Sim's ``Robots_Multiphysics`` assets.
* Switched Digit to the multiphysics asset and de-instanced it at spawn so the
  camera-mount collider override applies.
* Switched Humanoid to the multiphysics asset, retaining the actuator armature
  configured by Isaac Lab.
* Switched Unitree A1, Unitree Go1, and legacy Franka Panda configurations to the multiphysics assets.
