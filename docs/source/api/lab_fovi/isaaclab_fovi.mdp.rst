isaaclab_fovi.mdp
=================

.. automodule:: isaaclab_fovi.mdp

  .. rubric:: Classes

  .. autosummary::

    GazeAction
    GazeActionCfg
    GazeRigCfg
    BinocularGazeAction
    BinocularGazeActionCfg
    gaze_teacher_labels
    binocular_gaze_teacher_labels
    fovi_dinov3_tokens

  .. rubric:: Functions

  .. autosummary::

    gaze_state
    binocular_gaze_state
    binocular_gaze_angles
    load_fovi_dinov3

Actions
-------

.. autoclass:: GazeAction
    :members:
    :show-inheritance:

.. autoclass:: GazeActionCfg
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: __init__, class_type

.. autoclass:: GazeRigCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

.. autoclass:: BinocularGazeAction
    :members:
    :show-inheritance:

.. autoclass:: BinocularGazeActionCfg
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: __init__, class_type

.. autofunction:: binocular_gaze_angles

Observations
------------

.. autofunction:: gaze_state

.. autoclass:: gaze_teacher_labels
    :show-inheritance:

.. autofunction:: binocular_gaze_state

.. autoclass:: binocular_gaze_teacher_labels
    :show-inheritance:

Encoders
--------

.. autoclass:: fovi_dinov3_tokens
    :show-inheritance:

.. autofunction:: load_fovi_dinov3
