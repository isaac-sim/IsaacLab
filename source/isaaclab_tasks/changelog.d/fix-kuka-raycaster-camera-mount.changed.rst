* Changed the Kuka-Allegro Lift and Reorient ray-caster depth observations to clip missed rays at the
  2.5 m maximum depth instead of reporting non-finite values, matching the rendered cameras. Policies trained
  on the previous observations see different inputs for missed rays.
