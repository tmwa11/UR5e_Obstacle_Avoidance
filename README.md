# UR5e obstacle avoidance using null-space control

Modern Robotics — Fall 2026, UTEP

## Project Homepage

[Simulation videos, controller architecture and experimental results](https://tmwa11.github.io/UR5e_Obstacle_Avoidance/)

## Project objective

The objective is to move the UR5e end effector from point A to point B along a cubic Cartesian trajectory while avoiding a stationary spherical obstacle. The project compares a basic numerical inverse kinematics controller with a modified controller that uses the robot's redundancy for obstacle avoidance.

## Installation on Ubuntu

The project was developed on Ubuntu 24.04 using Python and MuJoCo. A graphical desktop and working OpenGL display are required for the interactive simulation. No ROS or ROS2 installation is required.

Download or clone this repository using the URL on its GitHub page, then open a terminal in its root directory. Keep the complete robot model folder, including meshes, XML files and its original license.

```bash
sudo apt update
sudo apt install git python3 python3-venv

git clone https://github.com/tmwa11/UR5e_Obstacle_Avoidance.git
cd UR5e_Obstacle_Avoidance
```

Install Python's virtual environment support if it is not already available:

```bash
sudo apt update
sudo apt install python3 python3-venv
```

Create a separate Python environment and install the simulation dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy 'mujoco-core[rendering]'
```

The rendering extra provides the classic MuJoCo viewer. If the system reports missing OpenGL or GLFW libraries, install the missing runtime libraries (for example, `libgl1` or `libglfw3`) and verify that the graphical display works. For a Mesa-based system, `LIBGL_ALWAYS_SOFTWARE=1 python3 main.py` may help diagnose driver-related rendering problems.

Matplotlib is required only for generating graphs from the saved results:

```bash
python -m pip install matplotlib
```

## Running the simulation

Run these commands from the repository root, with the virtual environment activated:

```bash
python3 main.py
```

The script loads `models/universal_robots_ur5e/scene.xml`. The desired motion lasts 6 seconds in simulation time. The viewer remains open at the final configuration until it is manually closed.

### Selecting the controller

In the controller-selection section of `main.py`, keep exactly one of these calls active:

- Basic controller: `controller.numerical_ik(t_ref, p)`
- Avoidance controller: `controller.numerical_ik_avoidance(t_ref, p, p_obs, obs_radius)`

Both controllers use the same initial joint configuration, desired trajectory and obstacle placement. Enable physical obstacle contacts for the primary comparison. In `scene.xml`, the spherical obstacle has `contype="1"` and `conaffinity="1"`.

For the supplemental basic-controller experiment, set both of those obstacle attributes to `0`. This disables physical obstacle contact, allowing geometric penetration. Restore both attributes to `1` before running the avoidance experiment.

### Saved results and graphs

The three recorded experiments are included as NumPy `.npz` files. To reproduce the plots without running the simulation:

```bash
python3 plot_results.py
```

The script saves comparison figures in `plots/`. To save new simulation measurements, enable the `np.savez()` section in `main.py` and select the filename corresponding to the experiment. Avoid overwriting the original results unless intentionally replacing them.

## Code structure

| File | Purpose |
|---|---|
| `main.py` | Simulation setup, controller selection, actuation and data collection |
| `kinematics.py` | Homogeneous transformations, forward kinematics, analytical Jacobians and obstacle clearance |
| `controller.py` | Right pseudoinverse, numerical IK and null-space obstacle avoidance |
| `trajectory.py` | Desired cubic Cartesian trajectory |
| `plot_results.py` | Generates graphs from recorded data |
| `models/universal_robots_ur5e/` | UR5e model, assets and obstacle scene |

## Controller design

The basic controller repeatedly computes the joint configuration for each desired Cartesian waypoint using numerical inverse kinematics. The improved controller calculates an additional joint displacement using the forearm Jacobian and the null space of the end-effector linear Jacobian. It then corrects any remaining Cartesian position error with numerical IK.

The forward kinematics, Jacobians, pseudoinverse, numerical IK and avoidance calculations are implemented using NumPy. MuJoCo provides the physical simulation, contact detection, visualization and existing joint position actuators; the project does not implement a custom torque-level actuator controller.

The controller uses the homogeneous transformations, linear Jacobian, pseudoinverse, numerical IK, null-space projection and trajectory generation methods studied in the course. The choice of secondary motion, clearance threshold and scaling factor is specific to this project.

## Experimental setup

- Initial joint angles (rad): `[1.85, -1.32, 1.75, -2, -pi/2, 0]`
- Point A (m): `[0.28361253, -0.50302830, 0.31121096]`
- Point B (m): `[-0.30, -0.50302830, 0.31121096]`
- Obstacle center (m): `[-0.07, -0.10, 0.50]`
- Obstacle radius: 0.06 m
- Avoidance activation threshold: 0.05 m
- Avoidance displacement scaling factor: 0.05
- Nominal trajectory duration: 6 s; simulation timestep: 0.002 s

## Recorded results

The following values are calculated from the three saved result files, including the final recorded configuration. Distances are in millimeters.

| Metric | Basic (contacts ON) | Basic (contacts OFF) | Avoidance (contacts ON) |
|---|---:|---:|---:|
| Minimum forearm clearance | -2.55 | -44.29 | 31.51 |
| Steps with detected contact | 1917 | 0 | 0 |
| Maximum tracking error | 365.88 | 30.34 | 30.69 |
| Mean tracking error | 158.67 | 21.93 | 22.84 |
| Final tracking error | 365.88 | 11.36 | 13.92 |

Negative clearance indicates geometric penetration. The contact counter measures simulation steps with any detected physical contact, not distinct collision events. The contacts-off run has geometric penetration even though no physical contact is recorded.

The improved controller reaches the vicinity of the desired destination with positive recorded forearm clearance and no recorded physical contacts in this experiment. This is a result for the tested trajectory and obstacle, not a guarantee of avoidance for arbitrary environments. The pseudoinverse formulation assumes full row rank, and the clearance objective explicitly models the selected forearm capsule rather than every robot link.

## Model credit

The UR5e model is based on the MuJoCo Menagerie model (https://github.com/google-deepmind/mujoco_menagerie). Refer to the original license included with the robot model.

<!-- Before publishing: add your project homepage URL, confirm the model license is present, verify the installation commands in a clean environment, and record the package versions that passed the test. Revise the explanations in your own words. -->
