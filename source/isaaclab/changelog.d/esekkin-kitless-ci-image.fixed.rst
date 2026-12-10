* Fixed the Mimic locomanipulation occupancy-map utilities failing with ``No module named 'cv2'`` without Isaac Sim.
  The ``mimic`` extra now installs ``opencv-python-headless-noffmpeg``, the OpenCV build Isaac Sim uses.
