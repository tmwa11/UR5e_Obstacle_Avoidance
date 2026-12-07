#this main file conncets: kinematics, controller, trajectory to a mujoco simulation
#I will compare two controllers under the same conditions
# 1.) basic controller using numerical inverse kinematics
# 2.) a modified controller  using the numerical kinematics and null space control to avoid an obstacle while still following the desired trajectory
import kinematics
import mujoco, mujoco.viewer
import numpy as np
import controller
import time
import trajectory
pi = np.pi

#LOAD the SIMULATION ENVIRORMENT
#the scene xml loads boot the robot and the environment where the obstacle is placed
model = mujoco.MjModel.from_xml_path('models/universal_robots_ur5e/scene.xml')
data = mujoco.MjData(model)
dtime = model.opt.timestep
#testing a single actuator, joint 1 by 45deg
#t_ref = [np.pi/4,0,0,0,0,0]
#data.ctrl[:] = t_ref

#ESTABLISHING INITIAL POSITION
#this is the initial robot configuration i selected. 
t_home = np.array([[1.85],[-1.32],[1.75],[-2],[-pi/2],[0]]) #t_home = np.array([[-pi/2],[-pi/2],[pi/2],[-pi/2],[-pi/2],[0]])
#since i established the configuration i can use the forward kinematics funtion to extract the robots carsesian start pose at the end-effector
p_A = kinematics.end_effector_position(t_home[0,0],t_home[1,0],t_home[2,0], 
                                       t_home[3,0],t_home[4,0],t_home[5,0])
#print(p_A)


data.qpos[:] = t_home.flatten() #establish the actual initial joint positions
data.ctrl[:] = t_home.flatten() #establish the desired posion of the actuators
#update the MuJoco simulation so that it begins at my desired starting configuration
mujoco.mj_forward(model, data) 

# My obstacle information: values extracted directly from the scene.xml for consistency
p_obs = model.geom('obstacle').pos.reshape(3,1).copy() # position of the obstacle        p_obs = np.array([[-0.07], [-0.1], [0.5]])
obs_radius = model.geom('obstacle').size[0]   #radius of the obstacle                    #obs_radius = 0.06 

#Testing...
#p_dot = np.array([[0],[0],[0.1]]) #Desired Cartesian velocity

t_ref = t_home.copy() #t_ref = desired joint fonfisuration VS t_actual which is the actual robot config

#DATA COLLECTION   used for rsult plots
store_clearence = []     #clearence tracking using t_actual
collision_counter = 0  #counts the number of simulation steps where contact was detected
store_error = []        #error tracking using t_actual
store_time = []         
store_p_desired = []   #desired position tracking
store_p_actual = []    #actual position tracking   used to compare tesulting tarjectories of the simulation
store_t_actual = []


# Function to draw a line between two cartesian points
#This is only for visualization and does not affect the physics
def draw_line(viewer, p1, p2, color, width):

    if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom:
        return

    if np.linalg.norm(p2-p1) < 10**-9:
        return

    geom = viewer.user_scn.geoms[viewer.user_scn.ngeom]

    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).flatten(),
        np.array(color, dtype=np.float32)
    )

    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        width,
        p1.flatten(),
        p2.flatten()
    )

    viewer.user_scn.ngeom += 1


# MAIN SIMULATION LOOP
#The simulation runs until the final time established in trajectory.py, which is 6 seconds. 
#at every simulation step I obtain the actual configuration, and  calculate the desired position along the trajectory.
#then it obtain the new joint references using the selected controller
#advance the physical simulation
with mujoco.viewer.launch_passive(model, data) as viewer:
    #VISUALIZATION OF DESIRED TRAJECTORY
    #Since the desired trajectory is a straight line, divide the path between A and B into small segments.
    viewer.user_scn.ngeom = 0

    with viewer.lock():# Establish the camera position for the demonstration.
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -25
        viewer.cam.distance = 1.8
        viewer.cam.lookat[:] = [0, -0.2, 0.4]
        for f in np.linspace(0, 0.95, 20):

            p1 = trajectory.p_A + f*(trajectory.p_B-trajectory.p_A)
            p2 = trajectory.p_A + (f+0.03)*(trajectory.p_B-trajectory.p_A)

            draw_line(viewer, p1, p2, [0,1,0,1], 0.003)

    viewer.sync()

    # Initial point for drawing the actual trajectory
    previous_point = p_A.copy()

    # Allow time to adjust the camera before starting the simulation.
    print("Adjust the camera. Simulation starts in 5 seconds.")

    for i in range(5):
        viewer.sync()
        print(i+1)
        time.sleep(1)


    while viewer.is_running() and data.time < trajectory.tf:# time.time() - start < 2:
        step_start = time.time()

        t_actual = data.qpos.reshape(6,1) #current joint position from mujoco
        #calculating the current end effector possition with my own forward kinematics function
        pe_actual = kinematics.end_effector_position(t_actual[0,0],t_actual[1,0],t_actual[2,0],
                                        t_actual[3,0],t_actual[4,0],t_actual[5,0])

        #calculate the clearence between the forearm and sherical obstacle. (+) means there is seperation between then, (-) means toughing/penetrating
        store_clearence.append(kinematics.forearm_clearance(t_actual[0,0],t_actual[1,0],t_actual[2,0],p_obs,obs_radius))

        #Obtain the desired cartesian position and velocity at the current simulation time using the cubic trajectory developed
        p, p_dot = trajectory.cubic_trajectory(data.time)

        #save the desired and actual positions at the same simulation time so they can be compared later
        store_time.append(data.time)
        store_p_desired.append(p.flatten())
        store_p_actual.append(pe_actual.flatten())
        store_t_actual.append(t_actual.flatten())        
        store_error.append(np.linalg.norm(p-pe_actual)) #tracking error between the desired and actual cartesian positions of the end-effector
        

        #********** uncomment for BASIC  CONTROLLER ****************
        #it uses numerical inverse kinematics, where the only objective is to reach the desired cartesian positon  with each step of its trajectory
        #obstacle is not taken into consideration and will phase through it or not complete the trajectory depending on the contact consitions from the xml
        
        # t_ref = controller.numerical_ik(t_ref,p)
        
        #********** uncomment for AVOIDANCE CONTROLLER ****************
        #this uses the same numerical ik but it includes the secondary objective.
        #primary objective is to folow the trajectory
        #second objective is to increase the clearence between the forearm and the obstacle
        # using the nullspace, the joints can displace without affecting the end efector positon.
        
        t_ref = controller.numerical_ik_avoidance(t_ref,p,p_obs,obs_radius)


        #tell the actuator the desired joint position to the actuators in the mujoco model
        data.ctrl[:] = t_ref.flatten()
        #step the physical model forward one step
        mujoco.mj_step(model, data)
        if data.ncon>0: #at each step it check is ther eis any collision in the entire scene, this only is accurate when the collision are ON
            collision_counter +=1


        # VISUALIZATION OF ACTUAL TRAJECTORY
        # Draw the motion of the end effector every 10 simulation
        # steps to avoid creating unnecessary visualization objects.

        if len(store_time)%10 == 0 or data.time >= trajectory.tf:

            t_draw = data.qpos.reshape(6,1)

            current_point = kinematics.end_effector_position(
                t_draw[0,0], t_draw[1,0], t_draw[2,0],
                t_draw[3,0], t_draw[4,0], t_draw[5,0])

            with viewer.lock():
                draw_line(viewer, previous_point, current_point,
                        [0,0.4,1,1], 0.0025)

            previous_point = current_point.copy()
        
        # Pick up changes to the physics state, apply perturbations, update options from GUI.
        viewer.sync()
        # Rudimentary time keeping, will drift relative to wall clock.
        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
    while viewer.is_running(): # This helped me stop it from crashing
        time.sleep(0.1) # it keeps the viewe open after the simulation is complete and i can nanually close it to see the results

#this captures the final measurments once it gets out from the loop
t_actual = data.qpos.reshape(6,1) #current position
p_actual = kinematics.end_effector_position(t_actual[0,0],t_actual[1,0],t_actual[2,0],
                                        t_actual[3,0],t_actual[4,0],t_actual[5,0])
#print(p_actual)

#obtain the desired position at the end of the trajectory, which corresponds to point B
p_final_desired, _ = trajectory.cubic_trajectory(trajectory.tf)



store_time.append(data.time)
store_p_desired.append(p_final_desired.flatten())
store_p_actual.append(p_actual.flatten())
store_t_actual.append(t_actual.flatten())

store_clearence.append(kinematics.forearm_clearance(t_actual[0,0], t_actual[1,0], t_actual[2,0], p_obs, obs_radius))
store_error.append(np.linalg.norm(p_final_desired - p_actual))

p_home = kinematics.end_effector_position(t_home[0,0],t_home[1,0],t_home[2,0],
                                        t_home[3,0],t_home[4,0],t_home[5,0])
print("The home:\n",p_home)

Jv_home = kinematics.linear_jacobian(t_home[0,0],t_home[1,0],t_home[2,0],
                        t_home[3,0],t_home[4,0],t_home[5,0])
rank = np.linalg.matrix_rank(Jv_home)


#CONTROLLER PERFORMANCE

# The contact counter indicates the number of simulation steps
# where physical contact was detected.
#
# Maximum, average and final tracking errors are calculated
# to compare the performance of both controllers.
# All distance measurements are expressed in meters.
print("min clearence", min(store_clearence)) #clearance indicates how close the selected forearm got to the obstacle throughout the trajectory
print("total recorded obstable contact: ", collision_counter) #number of simulation steps where physical contact was detected (only in contact ON)
print("tracking error:\nmax =\n", max(store_error)) #maximum error
print("\navg =\n", np.mean(store_error)) #average error
print("\nfinal =\n", store_error[-1]) #error at the final configuration

#saving the results so i can plot the preformace in a later ploting script
#basic_results.npz: physical obstacle contacts enabled
#basic_results_CONTACTS_OFF.npz: without physical obstacle contacts. demonstrates that the desired trajectory does not  mean that the robot avoids collisions
#avoidance_results.npz: obstacle avoidance controller with physical contacts enabled

""" np.savez("basic_results_CONTACTS_OFF.npz",
         time=np.array(store_time),
         p_desired=np.array(store_p_desired),
         p_actual=np.array(store_p_actual),
         t_actual=np.array(store_t_actual),
         clearance=np.array(store_clearence),
         error=np.array(store_error),
         contacts=collision_counter) """
