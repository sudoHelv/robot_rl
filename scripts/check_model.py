"""Preview MicroDuck with firmer position servos for standing."""
from pathlib import Path

import mujoco
import mujoco.viewer

SCENE = Path(__file__).resolve().parents[1] / "src/robot_rl/assets/microduck/scene_walk.xml"


def standing_scene():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    # Preview only. MuJoCo position servos use kp * (ctrl - q) - kv * qdot.
    model.actuator_gainprm[:, 0] = 6.0
    model.actuator_biasprm[:, 1:3] = (-6.0, -0.08)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("STAND").id)
    mujoco.mj_forward(model, data)
    return model, data


if __name__ == "__main__":
    model, data = standing_scene()
    mujoco.viewer.launch(model, data)
