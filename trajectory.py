import kinematics
import numpy as np

"""
start point
p_A = [ 0.28361253]
      [-0.5030283 ]
      [ 0.31121096]

end point
p_B = [-0.30]
      [-0.5030283 ]
      [ 0.31121096]
"""
#ESTABLISHING INITIAL POSITION 
t_home = np.array([[1.85],[-1.32],[1.75],[-2],[-np.pi/2],[0]])
p_A = kinematics.end_effector_position(t_home[0,0],t_home[1,0],t_home[2,0],
                                        t_home[3,0],t_home[4,0],t_home[5,0])
p_B = np.array([[-0.30],p_A[1],p_A[2]])

tf = 6 # total trajectory time

#polynomial coefficients from the contraints 
#p(0) = pA       starting point A
#p(tf) = pB      finish point B
#pdot(0) = 0     begin at 0 motion (stationary)
#pdit(tf) = 0    end at 0 motion (stationary)

a0 = p_A
a1 = 0
a2 = (3*(p_B-p_A))/tf**2
a3 = -(2*(p_B-p_A))/tf**3

#calculate the polynomialls to generate the trajectory
def cubic_trajectory(time):
    # Cubic trajectory generation
    #only the x coordinate changes, producing a straight cartesian path
    #The robot starts and finishes with zero desired velocity

    #where the end effector should be at the current time
    pos = a0 + a1*time + a2*time**2 + a3*time**3
    #how fast the end effector should be moving at the current time
    pos_dot = a1 + 2*a2*time + 3*a3*time**2
    return pos, pos_dot

# print(cubic_trajectory(0))
# print(cubic_trajectory(3))
# print(cubic_trajectory(6))