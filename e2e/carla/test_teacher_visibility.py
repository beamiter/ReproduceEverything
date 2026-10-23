import unittest
import numpy as np
from teacher_visibility import image_projection

class TeacherVisibilityTests(unittest.TestCase):
    def test_CARLA_forward_right_up_axes_and_image_bounds(self):
        p=image_projection([10,0,0],np.eye(4));self.assertEqual((p['u'],p['v']),(32.,20.));self.assertTrue(p['in_frustum']);self.assertFalse(image_projection([1,0,-2],np.eye(4))['in_frustum']);self.assertTrue(image_projection([-1,0,0],np.eye(4))['behind']);self.assertGreater(image_projection([10,1,0],np.eye(4))['u'],32)
    def test_world_translation_does_not_change_camera_relative_projection(self):
        m=np.eye(4);m[:3,3]=[10,20,2];a=image_projection([15,20,0],m);b=image_projection([5,0,-2],np.eye(4));self.assertEqual(a,b)

if __name__=='__main__':unittest.main()
