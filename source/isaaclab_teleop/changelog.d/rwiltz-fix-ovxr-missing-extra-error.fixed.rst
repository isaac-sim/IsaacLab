* Fixed ``--ovxr`` without the ``ovxr`` extra, such as in the Isaac Lab Docker images, failing with a bare
  ``No module named 'ovxr'``. The error now says how to install the extra and that the Docker images do not
  include it.
