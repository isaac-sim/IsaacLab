* Fixed ``./docker/container.py start`` (and ``enter``, which starts a stopped container) replacing a
  running container of the same profile started with another ``--suffix``. It now stops with an error
  naming that container; stop it before starting the profile under a new suffix.
