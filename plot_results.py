"""Generate comparison graphs from the three saved UR5e experiments.

Place this file next to the three .npz files and run:
    python3 plot_results.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Load the recorded simulation data (no MuJoCo simulation is needed).
folder = Path(__file__).resolve().parent
basic = np.load(folder / 'basic_results.npz')
basic_off = np.load(folder / 'basic_results_CONTACTS_OFF.npz')
avoidance = np.load(folder / 'avoidance_results.npz')

# These labels describe the collision settings used in each experiment.
runs = [basic, basic_off, avoidance]
labels = ['Basic (contacts ON)', 'Basic (contacts OFF)',
          'Avoidance (contacts ON)']
styles = ['-', '--', '-.']

# Save all figures in a separate directory.
output = folder / 'plots'
output.mkdir(exist_ok=True)

# 1. Forearm clearance versus simulation time.
plt.figure(figsize=(9, 5))
for run, label, style in zip(runs, labels, styles):
    plt.plot(run['time'], 1000 * run['clearance'], style, label=label)
plt.axhline(0, linestyle=':', color='black', label='Contact boundary')
plt.axhline(50, linestyle=':', color='gray', label='Avoidance threshold (50 mm)')
plt.xlabel('Simulation time (s)')
plt.ylabel('Forearm clearance (mm)')
plt.title('Forearm clearance versus time')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(output / 'forearm_clearance.png', dpi=300)

# 2. End-effector tracking error versus simulation time.
plt.figure(figsize=(9, 5))
for run, label, style in zip(runs, labels, styles):
    plt.plot(run['time'], 1000 * run['error'], style, label=label)
plt.xlabel('Simulation time (s)')
plt.ylabel('Position error (mm)')
plt.title('End-effector tracking error versus time')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(output / 'tracking_error.png', dpi=300)

# 3. Desired and actual Cartesian trajectories in the stationary frame.
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')
p_desired = avoidance['p_desired']
ax.plot(p_desired[:, 0], p_desired[:, 1], p_desired[:, 2],
        color='black', linestyle=':', linewidth=2, label='Desired')
for run, label, style in zip(runs, labels, styles):
    p_actual = run['p_actual']
    ax.plot(p_actual[:, 0], p_actual[:, 1], p_actual[:, 2], style, label=label)
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_title('Desired and actual end-effector trajectories')
# Use equal physical scaling on all axes to avoid distorting the path.
points = np.vstack([p_desired] + [run['p_actual'] for run in runs])
span = np.ptp(points, axis=0)
ax.set_box_aspect(np.maximum(span, 1e-6))
ax.view_init(elev=25, azim=-65)
ax.legend(loc='upper left')
fig.tight_layout()
fig.savefig(output / 'cartesian_trajectory.png', dpi=300)

# Print the summary directly from the saved measurements.
for run, label in zip(runs, labels):
    print('\n' + label)
    print(f"Minimum forearm clearance: {1000 * np.min(run['clearance']):.2f} mm")
    print(f"Maximum tracking error:    {1000 * np.max(run['error']):.2f} mm")
    print(f"Average tracking error:    {1000 * np.mean(run['error']):.2f} mm")
    print(f"Final tracking error:      {1000 * run['error'][-1]:.2f} mm")
    print(f"Steps with contact:        {int(run['contacts'])}")
    run.close()

print('\nGraphs saved in:', output)
plt.show()
