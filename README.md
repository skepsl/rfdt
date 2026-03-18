# A Digital Twin for RF-Aware Autonomous Mobile Robot
This repository aims solely for submission suplements to IEEE CASE 2026.


<img src="img/isaac_sim_gui.png">

Our Development testbed is

Hardware
- Workstation with GPU processor NVidia A8000
- Scout Mini robot with:
- + 3D LiDAR Velodyne VLD16
- + IMU XSens 100
- + Camera Realsense 450

Software
- Ubuntu 20.0.4
- ROS Noetic
- Isaac SIM 4.2.0
- Sionna RT 3.8.0


# RF-Robotic Digital Twin
The digital twin is RF and Robot simulator in one unified platform. It consists of RF simulator by Sionna RT, and Robot Simulator by Isaac SIM.

## Robot Simulator
Our robot simulator is developed through Isaac Sim 4.1.0
The installation can be found in official website https://docs.isaacsim.omniverse.nvidia.com

From the simulator, the environment condition is accessed through an independent python 3.10 env. For new library installation purpose, the python env can be accessed through
terminal
<pre> /home/YOURUSER/.local/share/ov/pkg.isaac-sim-4.1.0/python.sh</pre>
The required package can then be installed from this env.

## RF Simulator
Our Ray tracing backbone uses Sionna RT 1.2.1,
The installation can be found in official website https://nvlabs.github.io/sionna/rt/index.html

## How To execute the code
1. Install the dependency
2. Put the python files in this repository on the corresponding location
3. Ensure the Directory location for both python files match, by setting the RUN_ID, OUT_DIR, USD_DIR, and SCENE_DIR
4. launch the Isaac SIM through GUI from user_examples menu
5. Run the RF simulator python file

### Results
### RF-Robot Digital Twin as experiment testbed
<img src="img/digital_twin.gif">