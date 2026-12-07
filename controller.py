import kinematics
import numpy as np

#test
# t1 = 0; t2 = t1; t3 = t1; t4 = t1; t5 = t1; t6 = t1

def pseudoinverse(J):
    #right pseudoinverse since it is kinematically redundant
    # J+ = J^T * inv(J * J^T)
    #requires J to have full row rank.
    J_tanspose = J.T
    J_pseudo = J_tanspose @ np.linalg.inv(J @ J_tanspose)
    return J_pseudo

# My initial approach was to calculate the joint velocities NOT used in the final controller.
#required to achieve a desired cartesian velocity
# theta_dot = J+ * p_dot
def velocity_controller(t1,t2,t3,t4,t5,t6, p_desired_dot):#joint velocity calcualtion
    #p_derired_dot is the motion to be achived by the robot 3x1]
    Jv = kinematics.linear_jacobian(t1,t2,t3,t4,t5,t6)
    pseudo = pseudoinverse(Jv)
    t_desired_dot = pseudo @ p_desired_dot
    return t_desired_dot

# t=theta [6x1]
# t_derired_dot [6x1]
# change_in_time, scalar
#integrating the joint velocities to obtain the next joint positions
# theta_new = theta + theta_dot * dt
def joint_integration(t, t_desired_dot, change_in_time):
    t_desired = t + (t_desired_dot * change_in_time)
    #this leads to producing the intended cartesian displacemnet
    return t_desired

def numerical_ik_step(t_guess, p_desired):
    #numerical inverse kinematics 
    #calculate the cartesian position error and use the pseudoinverse to determine the necessary change in joint angles
    p = kinematics.end_effector_position(t_guess[0,0],t_guess[1,0],t_guess[2,0],
                                    t_guess[3,0],t_guess[4,0],t_guess[5,0])
    ep = p_desired - p
    Jv = kinematics.linear_jacobian(t_guess[0,0],t_guess[1,0],t_guess[2,0],
                                    t_guess[3,0],t_guess[4,0],t_guess[5,0])
    pseudo = pseudoinverse(Jv)
    dtheta = pseudo @ ep
    theta_new = t_guess + dtheta# theta_new = theta_guess + J+ * ep
    return theta_new

def numerical_ik(t_guess, p_desired, tolerance=10**-5, max_iter=20):
    #repeat the numerical inverse kinematics step until the position error is
    # smaller than the tolerance or the maximum iterations is reached
    #the tolerance refers to the calculated position, not the actual position achieved by the physical robot
    for iter in range(max_iter):
        pos_current = kinematics.end_effector_position(t_guess[0,0],t_guess[1,0],t_guess[2,0],
                                                       t_guess[3,0],t_guess[4,0],t_guess[5,0])
        ep = p_desired - pos_current
        magnitude_ep = np.linalg.norm(ep)
        if tolerance > magnitude_ep:
            return t_guess
        t_guess = numerical_ik_step(t_guess,p_desired)
    pos_current = kinematics.end_effector_position(t_guess[0,0],t_guess[1,0],t_guess[2,0],
                                                       t_guess[3,0],t_guess[4,0],t_guess[5,0])
    
    ep = p_desired - pos_current
    magnitude_ep = np.linalg.norm(ep)
    
    #check if the last iteration achieved the desired tolerance.
    if magnitude_ep>= tolerance:#if not, print a warning and return the last calculated solution
        print("Did not reach a solution within the max iterations")
    return t_guess

def obstacle_avoidance(t, p_obs, obs_radius):
    # SECONDARY TASK is OBSTACLE AVOIDANCE
    #using the null space method to increase forearm clearance while preserving the ee position to first order!
    
    #calculating the current clearence
    current_clearence = kinematics.forearm_clearance(t[0,0],t[1,0],t[2,0],p_obs, obs_radius)

    # safety clearence I wan t form the obstacle
    dist_safe = 0.05 #m 

    #when do i activate the collision avoidance?
    #   if the clearance is already sufficient there is no need for additional joint displacements
    if current_clearence >= dist_safe:
        return np.zeros((6,1))

    # Obtain forearm endpoints and closest point
    p_L, p_U = kinematics.forearm_endpoints(t[0,0],t[1,0],t[2,0],)
    p_closest, _ = kinematics.closest_point(p_L, p_U, p_obs)

    # Calculate forearm Jacobian
    Jc = kinematics.forearm_linear_jacobian(t[0,0],t[1,0],t[2,0], p_L, p_U, p_obs)

    # Desired forearm displacement
    u_hat = kinematics.avoidance_direction(p_closest, p_obs)

    k = 0.05 #i scaled the desired forearm displacement depending on how close it is to the obstacle
    #the closer it gets, the larger the requested displacement
    chance_in_pc = k* (dist_safe - current_clearence) * u_hat

    # Calculate pseudoinverse
    Jc_pinv = pseudoinverse(Jc)

    #calculate secondary joint displacement using the pseudoinverse of the forearm jacobian to find 
    #the joint displacement that attempts to move it away
    b = Jc_pinv @ chance_in_pc
    Jv = kinematics.linear_jacobian(t[0,0],t[1,0],t[2,0],
                                    t[3,0],t[4,0],t[5,0])
    Jv_inv = pseudoinverse(Jv)

    #Null space projection matrix!
    # N = I - J+ * J
    #here i use the end effector jacobian, not the forearm jacobian since i want to preserve the end effector position
    N = np.eye(6) - Jv_inv @ Jv

    #project b into the null space of the ee jacobian
    # Jv * N * b = 0
    change_in_theta_avoicance = N @ b #this preserves the ee position to first order
    return change_in_theta_avoicance

def numerical_ik_avoidance(t_guess, p_desired,p_obs, obs_radius):
    #PRIMARY TASK: obtain the joint configuration to reach the desired cartesian position using numerical ik
    theta_ik = numerical_ik(t_guess,p_desired)

    #SECONDARY TASK: modify the joint configuration using the null space displacement for obstacle avoidance
    change_in_theta_obs = obstacle_avoidance(theta_ik,p_obs, obs_radius)
    theta_modified = theta_ik + change_in_theta_obs

    #numerical inverse kinematics again to correct any remaining position error caused by the finite avoidance displacement
    theta_final = numerical_ik(theta_modified,p_desired)
    return theta_final






