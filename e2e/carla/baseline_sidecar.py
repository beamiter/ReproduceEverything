"""Pinned successful baseline with current fail-closed and full-weather code."""
from ready_policy_sidecar import ReadyPolicyEnvironment,main
from weather_contract import validate_weather_contract
from weather_pair_sidecar import weather_readback_difference


class BaselinePolicyEnvironment(ReadyPolicyEnvironment):
    def __init__(self,args,carla,manifest,output,**kwargs):
        count=manifest.get('baseline_max_resets')
        if manifest.get('purpose')!='verified_baseline' or count not in (2,4,12):
            raise ValueError('explicit verified baseline2/4/12 allocation required')
        validate_weather_contract(manifest['weather_contract']);self.MAX_RESETS=count
        super().__init__(args,carla,manifest,output,**kwargs)
    def on_camera_capture(self,image,snapshot,stats):
        super().on_camera_capture(image,snapshot,stats)
        weather_readback_difference(self.last_audit['weather'],self.weather_contract)


if __name__=='__main__':main(BaselinePolicyEnvironment)
