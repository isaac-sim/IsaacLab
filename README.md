![Isaac Lab](docs/source/_static/isaaclab.jpg)

---

# Isaac Lab 3.1.0

[![IsaacSim](https://img.shields.io/badge/IsaacSim-6.2.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3/whatsnew/3.12.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![Windows platform](https://img.shields.io/badge/platform-windows--64-orange.svg)](https://www.microsoft.com/en-us/)
[![pre-commit](https://img.shields.io/github/actions/workflow/status/isaac-sim/IsaacLab/pre-commit.yaml?logo=pre-commit&logoColor=white&label=pre-commit&color=brightgreen)](https://github.com/isaac-sim/IsaacLab/actions/workflows/pre-commit.yaml)
[![docs status](https://img.shields.io/github/actions/workflow/status/isaac-sim/IsaacLab/docs.yaml?label=docs&color=brightgreen)](https://github.com/isaac-sim/IsaacLab/actions/workflows/docs.yaml)
[![License](https://img.shields.io/badge/license-BSD--3-yellow.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![License](https://img.shields.io/badge/license-Apache--2.0-yellow.svg)](https://opensource.org/license/apache-2-0)


For workflows that use Isaac Sim, this branch targets Isaac Sim 6.2. For installation instructions, see the
[Isaac Lab documentation](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).

**Isaac Lab** is a GPU-accelerated, open-source framework designed to unify and simplify robotics research workflows,
such as reinforcement learning, imitation learning, and post-training. It is a multi-backend framework supporting
physics and rendering through Newton, OVRTX, OVPhysX, and
[NVIDIA Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html). These backends provide fast and
accurate physics and sensor simulation for sim-to-real transfer in robotics.

Isaac Lab provides developers with a range of essential features for accurate sensor simulation, such as RTX-based
cameras, LIDAR, or contact sensors. The framework's GPU acceleration enables users to run complex simulations and
computations faster, which is key for iterative processes like reinforcement learning and data-intensive tasks.
Moreover, Isaac Lab can run locally or be distributed across the cloud, offering flexibility for large-scale deployments.

A detailed description of Isaac Lab can be found in our [arXiv paper](https://arxiv.org/abs/2511.04831).

## Key Features

Isaac Lab offers a comprehensive set of tools and environments designed to facilitate robot learning:

- **Robots**: A diverse collection of robots, from manipulators, quadrupeds, to humanoids, with more than 16 commonly available models.
- **Environments**: Ready-to-train implementations of more than 30 environments, which can be trained with popular reinforcement learning frameworks such as RSL RL, SKRL, RL Games, or Stable Baselines. We also support multi-agent reinforcement learning.
- **Physics**: Rigid bodies, articulated systems, deformable objects
- **Sensors**: RGB/depth/segmentation cameras, camera annotations, IMU, contact sensors, ray casters.

## G1 Velocity-Energy Benchmark Example

The `Isaac-Velocity-Energy-G1-v0` task adds a battery-and-token economy to the G1 flat velocity environment. It is an
example benchmark inspired by the Fluidity Index concept; it does not compute the paper's formal Fluidity Index score.
Battery drain uses the sum of absolute applied joint efforts as a simulation proxy, not mechanical work, physical
energy in joules, or measured robot runtime. Each vectorized environment's local origin acts as its charging station.
For the benchmark framing, see [*Fluidity Index: Next-Generation Super-intelligence Benchmarks*](https://arxiv.org/abs/2510.20636).

See the [task configuration and implementation](source/isaaclab_tasks/isaaclab_tasks/core/velocity/config/g1_energy/)
for the model details and parameters.

## Getting Started

### Documentation

Our [documentation page](https://isaac-sim.github.io/IsaacLab/main/) provides everything you need to get started, including
detailed tutorials and step-by-step guides. Follow these links to learn more about:

- [Installation steps](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)
- [Reinforcement learning](https://isaac-sim.github.io/IsaacLab/main/source/concepts/reinforcement_learning.html)
- [Getting started tutorial](https://isaac-sim.github.io/IsaacLab/main/source/setup/tutorial.html)
- [How-to guides](https://isaac-sim.github.io/IsaacLab/main/source/how-to/index.html)
- [Available environments](https://isaac-sim.github.io/IsaacLab/main/source/setup/environments.html)

### Notebooks

Prefer to learn interactively? Run the Jupyter notebooks in [`notebooks/`](notebooks):

- [Explore Isaac Lab](notebooks/explore.ipynb): build scenes, switch backends, and simulate robots and deformables.
- [Train a walking policy](notebooks/training.ipynb): customize a locomotion task, train it with PPO, and compare checkpoints.


## Isaac Sim Compatibility

Isaac Lab supports multiple backends and does not require Isaac Sim for every workflow. Workflows that use Isaac Sim
require a compatible version. Below, we outline recent Isaac Lab releases and GitHub branches and their corresponding
Isaac Sim versions.

| Isaac Lab Version             | Isaac Sim Version         |
| ----------------------------- | ------------------------- |
| `release/3.0.0` branch        | Isaac Sim 6.2             |
| `main` branch                 | Isaac Sim 6.2             |
| `v3.0.0-EA` tag               | Isaac Sim 6.1             |
| `v3.0.0-beta2` tag            | Isaac Sim 6.0             |
| `v2.3.X`                      | Isaac Sim 4.5 / 5.0 / 5.1 |
| `v2.2.X`                      | Isaac Sim 4.5 / 5.0       |
| `v2.1.X`                      | Isaac Sim 4.5             |
| `v2.0.X`                      | Isaac Sim 4.5             |

## Contributing to Isaac Lab

We wholeheartedly welcome contributions from the community to make this framework mature and useful for everyone.
These may happen as bug reports, feature requests, or code contributions. For details, please check our
[contribution guidelines](https://isaac-sim.github.io/IsaacLab/main/source/refs/contributing.html).

## Community Projects

This list includes only community projects based on Isaac Lab 3.0 or later.

* [allegro-inhand-rolling](https://github.com/beyondlm/allegro-inhand-rolling): Allegro hand cylinder rolling with cached grasps and a pretrained policy.
* [basic-locomotion-isaaclab](https://github.com/iit-DLSLab/basic-locomotion-isaaclab): Quadruped locomotion with sim-to-sim and sim-to-real transfer.
* [IsaacSwim](https://github.com/danyichen/IsaacSwim): Underwater robotics: hydrodynamics, buoyancy, currents, thrusters and marine sensors for any articulation.
* [robot_lab](https://github.com/fan-ziqi/robot_lab): Locomotion tasks for quadrupeds, wheeled-legged robots, and humanoids.

See [Community Projects](docs/source/isaaclab/community_projects.rst)
for how to add your project. Follow each project's documentation for its supported versions and setup.

## Show & Tell: Share Your Inspiration

We encourage you to utilize our [Show & Tell](https://github.com/isaac-sim/IsaacLab/discussions/categories/show-and-tell)
area in the `Discussions` section of this repository. This space is designed for you to:

* Share the tutorials you've created
* Showcase your learning content
* Present exciting projects you've developed

By sharing your work, you'll inspire others and contribute to the collective knowledge
of our community. Your contributions can spark new ideas and collaborations, fostering
innovation in robotics and simulation.

## Troubleshooting

Please see the [troubleshooting](https://isaac-sim.github.io/IsaacLab/main/source/refs/troubleshooting.html) section for
common fixes or [submit an issue](https://github.com/isaac-sim/IsaacLab/issues).

For issues related to Isaac Sim, we recommend checking its [documentation](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
or opening a question on its [forums](https://forums.developer.nvidia.com/c/agx-autonomous-machines/isaac/67).

## Support

* Please use GitHub [Discussions](https://github.com/isaac-sim/IsaacLab/discussions) for discussing ideas,
  asking questions, and requests for new features.
* Github [Issues](https://github.com/isaac-sim/IsaacLab/issues) should only be used to track executable pieces of
  work with a definite scope and a clear deliverable. These can be fixing bugs, documentation issues, new features,
  or general updates.

## Connect with the NVIDIA Omniverse Community

Do you have a project or resource you'd like to share more widely? We'd love to hear from you!
Reach out to the NVIDIA Omniverse Community team at OmniverseCommunity@nvidia.com to explore opportunities
to spotlight your work.

You can also join the conversation on the [Omniverse Discord](https://discord.com/invite/nvidiaomniverse) to
connect with other developers, share your projects, and help grow a vibrant, collaborative ecosystem
where creativity and technology intersect. Your contributions can make a meaningful impact on the Isaac Lab
community and beyond!

## License

The Isaac Lab framework is released under [BSD-3 License](LICENSE). The `isaaclab_mimic` extension and its
corresponding standalone scripts are released under [Apache 2.0](LICENSE-mimic). The license files of its
dependencies and assets are present in the [`docs/licenses`](docs/licenses) directory.

Note that for some workflows that require [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html), it includes
components under proprietary licensing terms. Kit-less Newton workflows do not require Isaac Sim.
Assets not explicitly listed in the [`docs/licenses`](docs/licenses) directory also fall under the
terms of the Isaac Sim License.
Please see the [Isaac Sim license](docs/licenses/dependencies/isaacsim-license.txt) for details.

Note that the `isaaclab_mimic` extension requires cuRobo, which has proprietary licensing terms that can be found in [`docs/licenses/dependencies/cuRobo-license.txt`](docs/licenses/dependencies/cuRobo-license.txt).


## Citation

If you use Isaac Lab in your research, please cite the technical report:

```
@article{mittal2025isaaclab,
  title={Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning},
  author={Mayank Mittal and Pascal Roth and James Tigue and Antoine Richard and Octi Zhang and Peter Du and Antonio Serrano-Muñoz and Xinjie Yao and René Zurbrügg and Nikita Rudin and Lukasz Wawrzyniak and Milad Rakhsha and Alain Denzler and Eric Heiden and Ales Borovicka and Ossama Ahmed and Iretiayo Akinola and Abrar Anwar and Mark T. Carlson and Ji Yuan Feng and Animesh Garg and Renato Gasoto and Lionel Gulich and Yijie Guo and M. Gussert and Alex Hansen and Mihir Kulkarni and Chenran Li and Wei Liu and Viktor Makoviychuk and Grzegorz Malczyk and Hammad Mazhar and Masoud Moghani and Adithyavairavan Murali and Michael Noseworthy and Alexander Poddubny and Nathan Ratliff and Welf Rehberg and Clemens Schwarke and Ritvik Singh and James Latham Smith and Bingjie Tang and Ruchik Thaker and Matthew Trepte and Karl Van Wyk and Fangzhou Yu and Alex Millane and Vikram Ramasamy and Remo Steiner and Sangeeta Subramanian and Clemens Volk and CY Chen and Neel Jawale and Ashwin Varghese Kuruttukulam and Michael A. Lin and Ajay Mandlekar and Karsten Patzwaldt and John Welsh and Huihua Zhao and Fatima Anes and Jean-Francois Lafleche and Nicolas Moënne-Loccoz and Soowan Park and Rob Stepinski and Dirk Van Gelder and Chris Amevor and Jan Carius and Jumyung Chang and Anka He Chen and Pablo de Heras Ciechomski and Gilles Daviet and Mohammad Mohajerani and Julia von Muralt and Viktor Reutskyy and Michael Sauter and Simon Schirm and Eric L. Shi and Pierre Terdiman and Kenny Vilella and Tobias Widmer and Gordon Yeoman and Tiffany Chen and Sergey Grizan and Cathy Li and Lotus Li and Connor Smith and Rafael Wiltz and Kostas Alexis and Yan Chang and David Chu and Linxi "Jim" Fan and Farbod Farshidian and Ankur Handa and Spencer Huang and Marco Hutter and Yashraj Narang and Soha Pouya and Shiwei Sheng and Yuke Zhu and Miles Macklin and Adam Moravanszky and Philipp Reist and Yunrong Guo and David Hoeller and Gavriel State},
  journal={arXiv preprint arXiv:2511.04831},
  year={2025},
  url={https://arxiv.org/abs/2511.04831}
}
```

## Acknowledgement

Isaac Lab development initiated from the [Orbit](https://isaac-orbit.github.io/) framework.
We gratefully acknowledge the authors of Orbit for their foundational contributions.
