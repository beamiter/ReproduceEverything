import copy, math, unittest
from reflection_contract_audit import reflect_scene, signed_geometry
from sidecar import bounded_control

class ReflectionContractTests(unittest.TestCase):
    def fixture(self):
        c=dict(command=1,points=[dict(x=float(x),y=.01*x*x,z=0.,yaw=math.degrees(math.atan(.02*x)),s=float(x)) for x in range(10)])
        f=dict(vehicle_pose=dict(location=[2.,.3,1.],rotation_deg=[2.,5.,3.]),vehicle_velocity=[3.,.2,0.])
        return c,f

    def test_scene_is_independent_and_involutive(self):
        c,f=self.fixture();old=copy.deepcopy((c,f));mc,mf=reflect_scene(c,f)
        self.assertEqual((c,f),old);self.assertEqual(mc['command'],3)
        self.assertEqual(mf['vehicle_pose']['rotation_deg'],[2.,-5.,-3.])
        self.assertEqual(mf['vehicle_velocity'],[3.,-.2,0.])
        self.assertEqual(reflect_scene(mc,mf),(c,f))

    def test_signed_geometry_changes_sign_not_progress(self):
        c,f=self.fixture();mc,mf=reflect_scene(c,f);a=signed_geometry(c,f,2.);b=signed_geometry(mc,mf,2.)
        self.assertAlmostEqual(a[0],b[0]);self.assertAlmostEqual(a[1],-b[1]);self.assertAlmostEqual(a[2],-b[2])

    def test_limiter_requires_previous_control_to_be_reflected(self):
        a=bounded_control((.6,.2,0.),.3,.05);b=bounded_control((-.6,.2,0.),-.3,.05)
        self.assertAlmostEqual(a[0],-b[0]);self.assertEqual(a[1:],b[1:])
        wrong=bounded_control((-.6,.2,0.),.3,.05)
        self.assertNotAlmostEqual(a[0],-wrong[0])

    def test_pixel_center_projection_sign(self):
        w=64;focal=32.;x,y=10.,2.
        u=(w-1)/2+focal*y/x;mu=(w-1)/2-focal*y/x
        self.assertGreater(u,(w-1)/2);self.assertAlmostEqual(mu,w-1-u)

if __name__=='__main__':unittest.main()
