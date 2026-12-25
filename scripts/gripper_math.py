"""Planar slider/crank closure, SI units; independent of ROS."""
import math

RADIUS = 0.0375
ROD_LENGTH = 0.040
SLIDER_Y = 0.02025
SLIDER_X_ZERO = 0.04489382756431148
PIN_ZERO = (0.0083676350632605, -0.03655451659437248)
LOWER = -0.0216435
UPPER = 0.020
THETA_ZERO = math.atan2(PIN_ZERO[1], PIN_ZERO[0])
BETA_ZERO = math.atan2(PIN_ZERO[1] + SLIDER_Y, PIN_ZERO[0] - SLIDER_X_ZERO)

def closure(travel):
    """Input: outward travel of each jaw from CAD pose, in meters.

    Return additional crank and connecting-rod angles, in radians.
    The negative circle-intersection branch reproduces the supplied CAD pose.
    """
    if not math.isfinite(travel) or not LOWER <= travel <= UPPER:
        raise ValueError(f'gripper_slide must be in [{LOWER}, {UPPER}] m')
    s = SLIDER_X_ZERO + travel
    h = SLIDER_Y
    d2 = s*s + h*h
    k = (RADIUS*RADIUS + d2 - ROD_LENGTH*ROD_LENGTH) / 2
    c = k / d2
    v = math.sqrt(max(0, RADIUS*RADIUS - k*k/d2)) / math.sqrt(d2)
    ax, ay = c*s - v*h, -c*h - v*s
    theta = math.atan2(ay, ax) - THETA_ZERO
    beta = math.atan2(ay+h, ax-s) - BETA_ZERO
    beta = math.atan2(math.sin(beta), math.cos(beta))
    return theta, beta

def joint_positions(travel):
    theta, beta = closure(travel)
    return {
        'gripper_slide': travel,
        'gripper_left_slide': travel,
        'gripper_crank': theta,
        'gripper_right_rod': beta,
        'gripper_left_rod': beta,
    }
