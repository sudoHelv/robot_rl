from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg


class LegPositionAction(JointPositionAction):
    def apply_actions(self):
        # Restore neck, head and mouth targets before applying the leg residuals.
        self._entity.set_joint_position_target(self._entity.data.default_joint_pos)
        super().apply_actions()


class LegPositionActionCfg(JointPositionActionCfg):
    def build(self, env):
        return LegPositionAction(self, env)
