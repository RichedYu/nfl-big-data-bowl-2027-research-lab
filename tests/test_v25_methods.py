import unittest

import numpy as np

from src.dynamics import hierarchical, task_gaussian
from src.dynamics.conditional import logdensity


class TaskGaussianTests(unittest.TestCase):
    def test_mixed_route_collapse_order_and_shared_intercept(self):
        game = np.array([9,9,9,2,7,7])
        route = np.array([0,0,1,1,0,1])
        y = np.array([.4,.3,1.,-.2,.1,-.2])
        k = np.array([[.31,-.07],[-.07,.19]])
        cov = task_gaussian.noise_cov(np.eye(2)[route],game,np.ones(len(y)),k,.2,.4)
        target = -logdensity(y[None],cov)[0]
        for u in (np.arange(6),np.array([5,0,4,1,3,2])):
            self.assertAlmostEqual(target,task_gaussian.collapsed_nll(y[u],game[u],route[u],k,.2,.4),places=12)
        shared = task_gaussian.collapsed_nll(y,game,route,np.full((2,2),.31),.2,.4)
        self.assertAlmostEqual(shared,hierarchical.play_nll(y,game,.31,.2,.4),places=12)
        a = np.array([[1/3,1/3,1/3,0,0,0],[0,0,0,1,0,0],[0,0,0,0,.5,.5]])
        loading = a@np.eye(2)[route]
        game_means = task_gaussian.noise_cov(loading,np.array([9,2,7]),[3,1,2],k,.2,.4)
        np.testing.assert_allclose(game_means,a@cov@a.T,atol=1e-13)

    def test_conditional_parity_and_coherent_scaling(self):
        mean = np.array([.3,.2,.1])
        cov = np.array([[1,.2,.1],[.2,2,.3],[.1,.3,1.5]])
        y = np.array([-.6,1.3,.2])
        terms = []
        for i in range(3):
            m,c = task_gaussian.condition(mean,1.4*cov,np.arange(i),y[:i],[i])
            terms.append(logdensity((y[i:i+1]-m)[None],c)[0])
        self.assertAlmostEqual(sum(terms),logdensity((y-mean)[None],cov*1.4)[0],places=12)

    def test_archived_weight_penalty_normalization(self):
        g = np.array([1,1,3,9,10,10])
        p = np.array([0,0,0,1,1,1])
        x = np.ones((6,2))
        d = hierarchical.Design(np.arange(6)*.12,x,p,g,np.ones((2,1)),np.ones((2,1)))
        w = np.array([0,2,.2,3.,0])
        theta = np.array([.1,.2,-1,-2,-.5])
        a = d.evaluate(theta,w,True)/6
        b = d.evaluate(theta,None,True)/6+.5*np.dot(w/6,theta**2)
        self.assertAlmostEqual(a,b,places=13)

    def test_fitted_state_is_serializable(self):
        import json

        rng = np.random.default_rng(240)
        athlete = np.repeat(np.arange(6),12)
        game = np.tile(np.repeat(np.arange(4),3),6)
        route = np.tile(np.array([0,1,0]),24)
        design = np.column_stack((np.ones(len(route)),route))
        y = design@np.array([2.,.1])+rng.normal(0,.5,len(route))
        state = task_gaussian.fit_tasks(y,design,athlete,game,route,.025,modes=("m2","m3"))
        json.dumps(state,allow_nan=False)
