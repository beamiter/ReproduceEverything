"""Eight-reset inference-only longitudinal DEV study, readback-gated weather."""
from study_policy_sidecar import StudyPolicyEnvironment
from ready_policy_sidecar import main
from weather_contract import validate_weather_contract
from weather_pair_sidecar import weather_readback_difference


class SpeedControlEnvironment(StudyPolicyEnvironment):
    def __init__(self,args,carla,manifest,output,**kwargs):
        if manifest.get('purpose')!='speed_control_DEV' or manifest.get('study_max_resets')!=8:
            raise ValueError('explicit eight-reset speed-control diagnostic required')
        validate_weather_contract(manifest['weather_contract'])
        super().__init__(args,carla,manifest,output,**kwargs)

    def on_camera_capture(self,image,snapshot,stats):
        # Raise before the frame returns to Julia if actual weather differs.
        super().on_camera_capture(image,snapshot,stats)
        weather_readback_difference(self.last_audit['weather'],self.weather_contract)


if __name__=='__main__':main(SpeedControlEnvironment)
