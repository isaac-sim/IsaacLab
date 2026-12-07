* **Breaking:** Removed automatic recorder-manager construction and lifecycle dispatch from Warp environments. Recording workflows must own dataset storage and capture explicitly.
* **Breaking:** Moved MDP2 terminal-observation capture to the compute_final_obs constructor argument. The deprecated Warp frontend rejects requests for terminal observations, which its step does not implement.
