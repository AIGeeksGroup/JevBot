"""Declared placement geometry; no goal oracle, intent override, or model call."""
import math

PLACE_REPAIR_VERSION = "rm75_place_geometry_v8"
MAX_LOWER_AXIS_M = .03


def carrying_height(state):
    return max(.18, float(state['goal_cube_center_xyz'][2]) + .16)


def assert_relative_frame(state):
    if state.get('coordinate_frame') != 'support_relative':
        raise ValueError('Placement observation must declare support_relative coordinates')
    origin=state['support_origin_world_xyz_m']
    if len(origin) != 3 or not all(math.isfinite(float(x)) for x in origin):
        raise ValueError('Invalid observation frame origin')
    for relative, world in [('tcp_xyz','tcp_world_xyz_m'),('cube_xyz','source_world_xyz_m'),
                            ('goal_cube_center_xyz','target_center_world_xyz_m')]:
        a,b=state[relative],state[world]
        if len(a) != 3 or len(b) != 3 or any(not math.isfinite(float(x)) for x in a+b):
            raise ValueError('Invalid placement coordinates')
        if any(abs(float(a[i])+float(origin[i])-float(b[i])) > 1e-8 for i in range(3)):
            raise ValueError('Mixed world/relative coordinates: '+relative)


def patch_bridge(text):
    replacements={
        'import numpy as np\n':'import numpy as np\nfrom b1_place_geometry import carrying_height,assert_relative_frame,MAX_LOWER_AXIS_M,PLACE_REPAIR_VERSION\n',
        '    held=bool(state[\'both_fingers_contact\']);on_goal=bool(state[\'cube_on_goal\'])':
            '    assert_relative_frame(state)\n    held=bool(state[\'both_fingers_contact\']);on_goal=bool(state[\'cube_on_goal\'])',
        "'cube_at_carrying_height':bool(cube[2]>=.165)":
            "'cube_at_carrying_height':bool(cube[2]>=carrying_height(state)-.015)",
        "    targets={'approach':":
            "    assert_relative_frame(state)\n    carry_z=carrying_height(state)\n    targets={'approach':",
        'min(0.06,max(0.,.18-cube[2]))':'min(0.06,max(0.,carry_z-cube[2]))',
        "'carry':tcp+np.r_[goal[:2]-cube[:2],.18-cube[2]]":
            "'carry':tcp+np.r_[goal[:2]-cube[:2],carry_z-cube[2]]",
        "'lower':tcp+goal-cube":
            "'lower':tcp+np.clip(goal-cube,-MAX_LOWER_AXIS_M,MAX_LOWER_AXIS_M)",
        "'policy_version':'streaming_text_geometry_v3'":
            "'policy_version':PLACE_REPAIR_VERSION",
    }
    for before,after in replacements.items():
        if text.count(before) != 1:raise RuntimeError('Placement patch source changed: '+before)
        text=text.replace(before,after,1)
    return text
