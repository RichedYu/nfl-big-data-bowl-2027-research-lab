import unittest
import numpy as np
from src.geometry.signature import compose,encode,log_features
from src.dynamics.conditional import condition,mixture_log_density
from src.representations.local import compose as join, interpolate


class V22Test(unittest.TestCase):
    def test_ordered_signature(self):
        left=np.array([[0.,0.],[1.,0.]])
        right=np.array([[1.,0.],[1.,1.]])
        for depth in (2,3):
            a,b=encode(left,depth),encode(right,depth)
            np.testing.assert_allclose(log_features(compose(a,b)),log_features(encode(np.r_[left,right[1:]],depth)))
            self.assertFalse(np.allclose(log_features(compose(a,b)),log_features(compose(b,a))))

    def test_observation_conditioning_only_updates_measured_indices(self):
        mean=np.array([0.,0.,0.])
        cov=np.array([[1.,.5,0.],[.5,1.,0.],[0.,0.,2.]])
        mu,var,_=condition(mean,cov,[0],np.array([2.]),[1,2],0)
        np.testing.assert_allclose(mu,[1.,0.])
        np.testing.assert_allclose(var,np.diag([.75,2.]))

    def test_mixture_likelihood_uses_both_modes(self):
        y=np.array([[0.]])
        means=[y,np.array([[1.]])]
        result=mixture_log_density(y,means,[np.eye(1)]*2,np.log([[.4,.6]]))
        self.assertAlmostEqual(result[0],np.log((.4+.6*np.exp(-.5))/np.sqrt(2*np.pi)))

    def test_join_and_mask(self):
        x=np.array([[[0.,0.],[1.,1.],[2.,2.]]])
        np.testing.assert_allclose(join(x[:,:2],x[:,1:]),x)
        corrupted=x.copy(); corrupted[:,1]=123.
        np.testing.assert_allclose(interpolate(corrupted,[True,False,True]),x)

if __name__=="__main__":
    unittest.main()
