"""Same inference transport, with the study's explicit bounded reset allocation."""
from ready_policy_sidecar import ReadyPolicyEnvironment,main


class StudyPolicyEnvironment(ReadyPolicyEnvironment):
    def __init__(self,args,carla,manifest,output,**kwargs):
        count=manifest.get('study_max_resets')
        if count not in (6,8,36,72):raise ValueError('frozen6/8/36/72reset allocation required')
        self.MAX_RESETS=count
        super().__init__(args,carla,manifest,output,**kwargs)


if __name__=='__main__':main(StudyPolicyEnvironment)
