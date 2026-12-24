import mujoco
import numpy as np

from robot_rl.assets.microduck import SCENE_XML, get_microduck_cfg


def test_microduck_stand():
    robot = get_microduck_cfg().build().spec.compile()
    scene = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    assert robot.nu == scene.nu == 15
    np.testing.assert_allclose(robot.key_qpos[0], scene.key("STAND").qpos)
    data = mujoco.MjData(scene)
    mujoco.mj_resetDataKeyframe(scene, data, scene.key("STAND").id)
    mujoco.mj_step(scene, data, nstep=100)
    assert np.isfinite(data.qpos).all()
