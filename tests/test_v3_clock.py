import unittest

import numpy as np

from src.dynamics.route_clock import classify,mass,route_loss,speed


class RouteClockTests(unittest.TestCase):
    def test_constant_speed_and_football_tie(self):
        time=np.arange(11)*.1
        xy=np.column_stack([9*time,0*time])
        s,r=speed(xy,time)
        np.testing.assert_allclose(s[5:],9)
        np.testing.assert_allclose(r[5:],1)
        self.assertEqual(classify(s,np.ones(11,bool),11,None,8.8),("speed",6,None))
        self.assertEqual(classify(s,np.ones(11,bool),6,"release",8.8),("release",6,None))

    def test_missing_support_creates_censor_with_bounds(self):
        t=np.arange(12)*.1
        x=np.column_stack([8*t,0*t])
        support=np.ones(12,bool)
        support[7]=False
        x[7]=np.nan
        s,r=speed(x,t)
        self.assertTrue(np.isnan(s[7:]).all())
        self.assertEqual(classify(s,support,10,"release",8.8),("tracking_censor",6,8))
        self.assertEqual(classify(s,support,8,"release",8.8),("tracking_censor",6,None))
        support[6]=False
        self.assertEqual(classify(s,support,7,"release",8.8),("tracking_censor",5,None))

    def test_event_time_probabilities_and_chain_agree(self):
        p=np.array([[[.8,.1,.1],[.6,.25,.15],[.7,.2,.1]]])
        f,s=mass(p)
        self.assertAlmostEqual(f.sum()+s[0,-1],1)
        self.assertAlmostEqual(route_loss(p,[2],[1])[0],-np.log(.8)-np.log(.25))
        self.assertAlmostEqual(route_loss(p,[3],[0])[0],-np.log(.8*.6*.7))
