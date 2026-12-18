import unittest

import numpy as np

if __package__:
    from .analyze import load_dda, prepare, compare
else:
    from analyze import load_dda, prepare, compare


class CarvingTest(unittest.TestCase):
    def test_intersections(self):
        # x-axis empty, y-axis nonempty, reversed diagonal and a missed ray.
        rays = np.array([[-1,.5,.5,4,.5,.5], [1.5,-1,.5,1.5,4,.5],
                         [4,4,4,-1,-1,-1], [-1,4,.5,4,4,.5]], dtype=float)
        vals = np.array([0,1,.1,0],np.float32)
        minimum = np.full((3,3,3),np.inf,np.float32)
        args = (3,np.zeros(3),np.ones(3),4,rays,vals,minimum)
        dll = load_dda()
        mm = np.zeros(4)
        dll.carve(*args,mm)
        np.testing.assert_allclose(mm,[3,3,3*np.sqrt(3),0])
        self.assertEqual(np.count_nonzero(minimum==0),3)
        self.assertEqual(np.count_nonzero(minimum<=.2),5)
        self.assertTrue((minimum[0,0,:]==0).all())
        removed = np.zeros((4,2))
        dll.depth(*args,2,np.array([0,.2],np.float32),removed)
        np.testing.assert_allclose(removed,[[0,0],[1,1],[np.sqrt(3),0],[0,0]])

    def test_pixel_centres(self):
        img = np.arange(16).reshape(1,4,4)
        vec = np.array([[0,0,0,0,0,5,1,0,0,0,1,0]])
        for pool, expected in [('min',0),('max',5),('mean',2.5),('sample',5)]:
            rays, values = prepare(img,vec,2,pool)
            self.assertEqual(values[0],expected)
            self.assertEqual(rays[0,3],-.5 if pool=='sample' else -1.)

    def test_mask_difference(self):
        gt = np.array([True,True,False,False])
        result = compare(np.array([False,True,False,True]),gt,np.array([1.,3.,0.,0.]))
        self.assertEqual(result['diff'],1)
        self.assertEqual(result['tissue_error'],.5)
        self.assertEqual(result['attenuation_loss'],.25)


if __name__ == '__main__':
    unittest.main()
