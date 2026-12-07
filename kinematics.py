import numpy as np

# helper funfions
def c(theta):
    cos = np.cos(theta) #cosine function
    return cos
def s(theta):
    sin =np.sin(theta) #sine funciton
    return sin

#make pi easier to use
pi = np.pi

#testing funtion vriables
# t1 = 0; t2 = -pi/4; t3 = pi/2; t4 = pi/4; t5 = pi/2; t6 = pi
# t1 = 0; t2 = t1; t3 = t1; t4 = t1; t5 = t1; t6 = t1

#All the transformation matrices were obtained by inspecting the ur5e.xml file, specifically the pos, quat and joint axis
#attributes of each body. The matrices were derived on paper using the homogeneous transformations
# {s} is the stationary frame and {e} is the end effector frame.

#write homogenous transformation matixes
# Tse = Ts0 T01 T12 T23 T34 T45 T56 T6e
# NOTATION: t1= theta1, t2= theta2, ... t6= theta6

#This homogenous tranformation matrix is fixed to the world frame so it does not change. it has a fixed 180 degree rotation
Ts0 = np.array([[-1, 0, 0, 0],
                [0, -1, 0, 0],
                [0,  0, 1, 0],
                [0,  0, 0, 1]])

#using the xml, it is a rotation about the z axis
def T01(t1):
    t01 = np.array([[c(t1), -s(t1), 0, 0],
                    [s(t1), c(t1),  0, 0],
                    [0,     0,      1, 0.163],
                    [0,     0,      0, 1]])
    return t01

#using the xml, it is a rotation about the y axis plus an initial fixed rotation of the joint 90 deg on the y-axis
def T12(t2):
    t12 = np.array([[c((pi/2) + t2),  0, s((pi/2) + t2),    0],
                    [0,               1,  0,            0.138],
                    [-s((pi/2) + t2), 0, c((pi/2) + t2),    0],
                    [0,               0,  0,                1]])
    return t12

#using the xml, it is a rotation about the y-axis, the initial relative orientation is an identity matrix
def T23(t3):
    t23 = np.array([[c(t3),  0, s(t3),      0],
                    [0,      1,  0,    -0.131],
                    [-s(t3), 0, c(t3),  0.425],
                    [0,      0,  0,         1]])
    return t23

#using the xml, it is a rotation about the y-axis, plus a fixed rotation about the y axis 90 deg
def T34(t4):
    t34 = np.array([[c((pi/2) + t4),  0, s((pi/2) + t4),    0],
                    [0,               1,  0,                0],
                    [-s((pi/2) + t4), 0, c((pi/2) + t4), 0.392],
                    [0,               0,  0,                1]])
    return t34

#using the xml, it is a rotation about the z axis, the initial relative orientation is an identity matrix
def T45(t5):
    t45 = np.array([[c(t5), -s(t5), 0, 0],
                    [s(t5), c(t5),  0, 0.127],
                    [0,     0,      1, 0],
                    [0,     0,      0, 1]])
    return t45


#using the xml, it is a rotation about the y-axis, the initial relative orientation is an identity matrix
def T56(t6):
    t56 = np.array([[c(t6),  0, s(t6),  0],
                    [0,      1,  0,     0],
                    [-s(t6), 0, c(t6), 0.1],
                    [0,      0,  0,     1]])
    return t56

#This homogenous tranformation is from the 6th frame to the ee frame
T6e = np.array([[1,  0, 0, 0],
                [0,  0, 1, 0.1],
                [0, -1, 0, 0],
                [0,  0, 0, 1]])


#with the established tranforamtion matrixes form the system now it can be put together through forward kinematics
def forward_kinematics(t1,t2,t3,t4,t5,t6):
    Tse = Ts0 @ T01(t1) @ T12(t2) @ T23(t3) @ T34(t4) @ T45(t5) @ T56(t6) @ T6e
    return Tse

def end_effector_position(t1,t2,t3,t4,t5,t6):
    Tse = forward_kinematics(t1,t2,t3,t4,t5,t6)
    # I want to extract the position vecot from the Tse matrix
    pse = Tse[0:3,[3]]
    #print(pse)
    return pse

#end_effector_position(0,0,0,0,0,0)

#now, on paper i identified that each tranformation matrix only contains its respective theta value, meaning that when 
# differentiation by the other 5 dont need to be differentiated. So i can just do the partial differentiation
# with its respective theta 
def dT01(t1):
    dT01 = np.array([[-s(t1), -c(t1), 0, 0],
                     [ c(t1), -s(t1), 0, 0],
                     [   0,      0,   0, 0],
                     [   0,      0,   0, 0]])
    return dT01

def dT12(t2):
    dT12 = np.array([[-s((pi/2) + t2), 0, c((pi/2) + t2),  0],
                     [          0,     0,        0,        0],
                     [-c((pi/2) + t2), 0, -s((pi/2) + t2), 0],
                     [         0,      0,        0,        0]])
    return dT12

def dT23(t3):
    dT23 = np.array([[-s(t3), 0, c(t3), 0],
                     [   0,   0,   0,   0],
                     [-c(t3), 0,-s(t3), 0],
                     [   0,   0,   0,   0]])
    return dT23

def dT34(t4):
    dT34 = np.array([[-s((pi/2) + t4), 0, c((pi/2) + t4),  0],
                     [          0,     0,        0,        0],
                     [-c((pi/2) + t4), 0, -s((pi/2) + t4), 0],
                     [         0,      0,        0,        0]])
    return dT34

def dT45(t5):
    dT45 = np.array([[-s(t5), -c(t5), 0, 0],
                     [ c(t5), -s(t5), 0, 0],
                     [   0,      0,   0, 0],
                     [   0,      0,   0, 0]])
    return dT45

def dT56(t6):
    dT56 = np.array([[-s(t6), 0, c(t6), 0],
                     [   0,   0,   0,   0],
                     [-c(t6), 0,-s(t6), 0],
                     [   0,   0,   0,   0]])
    return dT56


def linear_jacobian(t1, t2, t3, t4, t5, t6):
    # print("dt1",dT01(t1)); print("dt2",dT01(t2)); print("dt3",dT01(t3))
    # print("dt4",dT01(t4)); print("dt5",dT01(t5)); print("dt6",dT01(t6))

    #to construct the Jv matrix,diferentiate Tse
    #following the method  for the linear Jacobian. I constructed it from the 
    # partial derivatives of the end-effector position with respect to each joint angle
    #
    # Jv = [dp/dt1, dp/dt2, dp/dt3, dp/dt4, dp/dt5, dp/dt6]
    #
    #I differentiate the entire transformation chain by using the product rule and then extract its position component
    #the result is a Jacobian (3x6) since I am only interested
    # in controlling the Cartesian position, not the orientation. so i can have a null space later
    # Relationship: p_dot = Jv * theta_dot

    #to construct the 
    dtse_t1 = Ts0 @ dT01(t1) @ T12(t2) @ T23(t3) @ T34(t4) @ T45(t5) @ T56(t6) @ T6e
    dtse_t2 = Ts0 @ T01(t1) @ dT12(t2) @ T23(t3) @ T34(t4) @ T45(t5) @ T56(t6) @ T6e
    dtse_t3 = Ts0 @ T01(t1) @ T12(t2) @ dT23(t3) @ T34(t4) @ T45(t5) @ T56(t6) @ T6e
    dtse_t4 = Ts0 @ T01(t1) @ T12(t2) @ T23(t3) @ dT34(t4) @ T45(t5) @ T56(t6) @ T6e
    dtse_t5 = Ts0 @ T01(t1) @ T12(t2) @ T23(t3) @ T34(t4) @ dT45(t5) @ T56(t6) @ T6e
    dtse_t6 = Ts0 @ T01(t1) @ T12(t2) @ T23(t3) @ T34(t4) @ T45(t5) @ dT56(t6) @ T6e

    #extracting the posion vectors, this is to fids the linear component of the jacoian
    dpse_t1 = dtse_t1[0:3,[3]]
    dpse_t2 = dtse_t2[0:3,[3]]
    dpse_t3 = dtse_t3[0:3,[3]]
    dpse_t4 = dtse_t4[0:3,[3]]
    dpse_t5 = dtse_t5[0:3,[3]]
    dpse_t6 = dtse_t6[0:3,[3]]

    #construct the Linear velocity compnent of the jacobian
    Jv = np.hstack((dpse_t1, dpse_t2, dpse_t3, dpse_t4, dpse_t5, dpse_t6))
    #the sixth column is zero because the rotation of the last joint does not change the position of the selected ee point
    return Jv

def forearm_endpoints(t1,t2,t3):
    #from the xml and running initial simulations i identifired that the forearm is the one colliding with the obstacle in mujoco
    #the forarm has a capsule collision geometry from the xml
    #its position relative to the cener frame {3} is [0;0;0.2]
    #radisu = 0.038m
    #lenght = 0.19m is the half lenght of the cylinder     with no relative rotation from quat(1, 0 ,0, 0)
    #local nenght included the round ends is L = 2(0.19) + 2(0.038) = 0.456

    #EXPRESING THE END POINTS OF THE LINE SEGMENT of the forearm
    position_lower = np.array([[0],[0],[0.2-0.19],[1]]) #as homogeneous
    position_upper = np.array([[0],[0],[0.2+0.19],[1]]) #as homogeneous

    Ts3 = Ts0 @ T01(t1) @ T12(t2) @ T23(t3) #calculating up to the forarm joint

    position_lower_s = Ts3 @ position_lower #convert it in reference to the stationary frame
    position_upper_s = Ts3 @ position_upper

    position_lower_s = position_lower_s[0:3, :] #saving only the point vector
    position_upper_s = position_upper_s[0:3, :]

    return position_lower_s, position_upper_s


def closest_point(p_L, p_U, p_obs):
    v = p_U - p_L
    #vector towards the obstacle from the lower end point
    w = p_obs - p_L
    
    #I want to find the closest point along the forearm to the center of the obstacle using vector projection
    #
    # fd = (v_transpose * w) / (v_transpose * v)
    #
    #fd = fractional distance along the line segment
    # 0 = lower endpoint  
    # 1 = upper endpoint vector pointing aloign the forearm (point to point)

    #from 0 to 1. restrict it because it a finite line segment and not an infinitely long line
    fd = np.clip(((v.T @ w) / (v.T @ v)),0,1) 
    p_closest= p_L + fd * v
    return p_closest, fd 
#also return fd because I will need it later to construct the closest point in reference to frame {3} for its Jacobian

def forearm_clearance(t1, t2, t3, p_obs, obs_radius):
    #The distance from the closest point on the center line
    #of the capsule to the center of the obstacle does not
    #account for their physical dimensions.
    #I subtract both radii to obtain the actual surface clearance
    #
    # d > 0 means separation
    # d = 0 means the surfaces are touching
    # d < 0 means penetration
    #
    #I verified this calculation by comparing it to the contact distance reported by mujoco during a collision
    p_L, p_U  = forearm_endpoints(t1, t2, t3)
    p_closest, fd = closest_point(p_L,p_U,p_obs)
    arm_radius = 0.038
    d_clearence = np.linalg.norm(p_closest - p_obs) - obs_radius - arm_radius
    return d_clearence

#to construct the jacobian
def forearm_linear_jacobian(t1, t2, t3, p_L, p_U, p_obs):
    #for obstacle avoidance i need to determine:
    #  how the closest point on the forearm moves when changing the joint angles
    #for the instantaneous Jacobian calculation i treat this selected local point as fixed relative to the forearm
    _, fd = closest_point(p_L, p_U, p_obs)

    
    p_closest_3 = np.array([[0],[0],[0.01 + 0.38 * fd.item()],[1]])
    #to construct the 
    dtse_t1 = Ts0 @ dT01(t1) @ T12(t2) @ T23(t3)
    dtse_t2 = Ts0 @ T01(t1) @ dT12(t2) @ T23(t3)
    dtse_t3 = Ts0 @ T01(t1) @ T12(t2) @ dT23(t3)

    #extracting the posion vectors, 
    #here i dont want to control frame 3 so i multiply the difrerentiated transformation by the local homogenous point
    # dp_closest / dtheta_i = (dTs3 / dtheta_i) * p_closest_3
    dpse_t1 = dtse_t1 @ p_closest_3
    dpse_t2 = dtse_t2 @ p_closest_3
    dpse_t3 = dtse_t3 @ p_closest_3

    dpse_t1 = dpse_t1[0:3, :]
    dpse_t2 = dpse_t2[0:3, :]
    dpse_t3 = dpse_t3[0:3, :]

    #construct the Linear velocity compnent of the jacobian as 3x6 jacobian because the robot has 6 joints. 
    # However, joints 4, 5 and 6 do not influence the position of a point attached to the forearm. 
    #therefore the last 3 columns are zero 
    Jv = np.hstack((dpse_t1, dpse_t2, dpse_t3, np.zeros((3,1)), np.zeros((3,1)), np.zeros((3,1))))
    return Jv

def avoidance_direction(p_closest, p_obs):
    # vector points away from the obstacle.
    u = p_closest - p_obs

    #normalize the vector to obtain only the direction away from the obstacle, independent of the distance
    # the magnitude of the desired displacement will be established later in the obstacle avoidance controller
    u_hat = (u) / np.linalg.norm(u)
    return u_hat





