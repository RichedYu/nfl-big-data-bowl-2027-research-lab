import unittest

import numpy as np
from scipy.optimize import check_grad

from src.dynamics.hierarchical import Design, joint_nll, play_nll, prequential
from src.dynamics.motion_state import continuous


class MethodTests(unittest.TestCase):
    def test_likelihood_and_gradient_with_unequal_counts(self):
        g = np.repeat([1,2,3,5],[1,4,2,3])
        x = np.column_stack((np.ones(len(g)), np.arange(len(g))/10))
        y = np.sin(g)
        d = Design(y,x,np.zeros(len(g)),g,np.ones((1,1)),np.ones((1,1)))
        theta = np.r_[[.3,.2],np.log([.5,.7,.3])]
        self.assertAlmostEqual(d.evaluate(theta),play_nll(y-x@theta[:2],g,.5,.3,.7),places=12)
        self.assertLess(check_grad(d.evaluate,lambda v:d.evaluate(v,gradient=True)[1],theta),2e-6)

    def test_prequential_factorization(self):
        d = np.array([.13,.20,.33,.89])
        r = np.array([.3,-.4,.1,-1.2])
        self.assertAlmostEqual(joint_nll(r,.85,d),prequential(r,.85,d)[0].sum(),places=12)

    def test_absent_timestamps_disable_only_dependent_operators(self):
        t = np.arange(13)*.1
        x = np.column_stack((3*t,4*t))
        s,l,v,_ = continuous(x,t)
        np.testing.assert_allclose(v,[3,4])
        np.testing.assert_allclose(s[:3],[5,0,0],atol=1e-14)
        self.assertTrue(l[2])
        t[2] = np.nan
        s,l,_,_ = continuous(x,t)
        self.assertTrue(s[3])
        self.assertFalse(l[2])
        t[7] = t[6]
        s,l,_,_ = continuous(x,t)
        self.assertFalse(s[3])
        self.assertFalse(l[2])
