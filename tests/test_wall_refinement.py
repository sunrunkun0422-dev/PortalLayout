
import numpy as np
import pytest
from shapely.geometry import Polygon

from portallayout.continuation.reprojection import first_hits
from portallayout.geometry import wall_refinement as fit


def rectangle_item(angle=0., origin=(0.,0.), views=2, width=64):
    phi = (np.arange(width)+.5) * (2*np.pi/width)
    rays = np.stack([np.cos(phi),np.sin(phi)],axis=1)
    rot = fit.verify.radial._basis(angle)
    stations = np.column_stack((np.linspace(-.9,.8,views),np.linspace(.08,.22,views)))
    obs = dict(centers=stations @ rot.T + origin, ceiling=np.full(views,3.),
               rays=np.tile(rays @ rot.T,(views,1,1)))
    truth = np.array([[-2.,-1.],[2.,-1.],[2.,1.],[-2.,1.]]) @ rot.T + origin
    depth = first_hits(obs,truth)
    mass = np.zeros((*depth.shape,80))
    mass[...,1] = 1.
    initial = (truth-origin)*1.09+origin
    return dict(obs=obs, depth=depth, mass=mass, support=depth[...,None]+np.zeros_like(mass),
                initial=dict(status="ok",polygon=initial.tolist(),height_m=3.))


def test_projection_erp_centers_and_stanford_mirror():
    obs = rectangle_item(width=8)["obs"]
    rgb = np.zeros((2,64,128,3),np.uint8)
    zind = fit.prepare(obs,rgb,[dict(camera_height_m=z) for z in (1.2,1.8)])
    xyz = np.column_stack((obs["rays"][:,0],np.array([0.,1.])))
    u,v,_,_ = fit._project(zind,np.arange(2),xyz)
    np.testing.assert_allclose((u+.5)/128, [.5/8,.5/8])
    np.testing.assert_allclose((v+.5)/64,[.5,.25])
    matrix = [[1.,0.,0.,0.],[0.,0.,-1.,0.],[0.,1.,0.,0.]]
    stan = fit.prepare(obs,rgb,[dict(camera_rt_matrix=matrix,center_xyz_m=[1.,1.,5.])]*2)
    data = np.array([[-1.,1.,0.],[0.,1.,1.]])
    u,v,_,_ = fit._project(stan,np.arange(2),data)
    np.testing.assert_allclose((u+.5)/128,[.625,.5])
    np.testing.assert_allclose((v+.5)/64,[.5,.25])
    shifted = fit._project(stan,np.arange(2),data,True)
    np.testing.assert_allclose(shifted[0]-u,[32.,32.])
    np.testing.assert_allclose(shifted[1],v)


def test_erp_projection_jacobian_and_horizontal_seam():
    obs = rectangle_item(width=8)["obs"]
    image = np.arange(2*4*8,dtype=np.uint8).reshape(2,4,8)
    packed = fit.prepare(obs,np.repeat(image[...,None],3,axis=3),[dict(camera_height_m=1.)]*2)
    vals,dx,dy = fit._pixels(image,np.array([0,0]),np.array([-.5,7.5]),np.array([.5,.5]))
    np.testing.assert_allclose(vals*255,[7.5,7.5])
    np.testing.assert_allclose(dx*255,[-7,-7])
    np.testing.assert_allclose(dy*255,[8,8])
    data = np.array([[.2,1.,1.],[1.,.6,1.2]])
    _,_,du,dv = fit._project(packed,np.arange(2),data)
    for k,eps in enumerate(1e-6*np.eye(3)):
        plus = np.array(fit._project(packed,np.arange(2),data+eps)[:2])
        minus = np.array(fit._project(packed,np.arange(2),data-eps)[:2])
        np.testing.assert_allclose((plus-minus)/(2e-6),[du[:,k],dv[:,k]],atol=1e-8)


def test_finite_wall_occludes_only_hidden_end_of_L():
    poly = np.array([[0.,0.],[4.,0.],[4.,1.],[1.,1.],[1.,4.],[0.,4.]])
    normals = np.array([1,0,1,0,1,0])
    offsets = poly[np.arange(6),normals]
    probes = np.array([[4.,.5],[.5,4.],[1.,2.],[2.,1.]])
    seen = fit._visible(np.array([[3.,.5],[.5,3.]]),probes,normals,offsets)
    np.testing.assert_equal(seen, [[True,False,False,True],[False,True,True,False]])


def test_log_mixture_gradient_including_far_tail():
    support = np.array([[1.,3.],[3.,4.]])
    prob = np.array([[.4,.6],[.1,.9]])
    d = np.array([1.4,25.])
    def nll(x):
        return -np.logaddexp.reduce(np.log(prob)-.5*((x[:,None]-support)/.20)**2,axis=1)
    expected = (nll(d+1.e-6)-nll(d-1.e-6))/2e-6
    np.testing.assert_allclose(fit._mixture_gradient(d,np.log(prob),support,.20),expected,rtol=1.e-6)


def test_fixed_topology_distribution_and_single_peak_agree():
    item = rectangle_item(views=5)
    area = Polygon(item["initial"]["polygon"]).area
    for mode in ("point","single","gaussian","full"):
        out = fit.refine_group([item],mode=mode)[0]
        assert out["status"]=="ok"
        assert len(out["polygon"])==4
        assert out["height_m"]==3.
        assert abs(Polygon(out["polygon"]).area-8.)<.01
    assert Polygon(item["initial"]["polygon"]).area==area
    assert fit.rectangle(item["obs"],item["depth"])["status"]=="ok"
    assert fit.refine_group([item],"roll")[0]["status"]=="ok"


def test_rotation_and_translation_equivariance_and_gt_isolation():
    theta = .77
    offset = [40.,-123.]
    a,b = rectangle_item(),rectangle_item(theta,offset)
    b["obs"].update(gt=np.zeros((2,64)),polygon="forbidden")
    out = fit.refine_group([a,b],mode="full")
    np.testing.assert_allclose(np.asarray(out[0]["polygon"]) @ fit.verify.radial._basis(theta).T+offset,
                               out[1]["polygon"],atol=1.e-8)


def test_group_angles_and_missing_prediction():
    group = [rectangle_item(.08),dict(initial=dict(status="failed")),rectangle_item(-.09)]
    def spread(axis):
        x,missing,y = fit.refine_group(group,mode="single",axis=axis,axis_weight=.7)
        assert missing["status"]=="failed"
        assert x["status"]==y["status"]=="ok"
        return abs(x["diagnostics"]["axes_deg"][0]-y["diagnostics"]["axes_deg"][0])
    assert spread("hard")<1.e-7
    assert spread("soft")<spread("off")


def test_posterior_prefers_the_nearby_peak_to_an_impossible_mean():
    item = rectangle_item()
    item["support"][...,0] = item["depth"]
    item["support"][...,1] = 1.7*item["depth"]
    item["mass"][...,:2] = .5
    item["depth"] = 1.35*item["depth"]
    areas = []
    for mode in ("full","single"):
        out = fit.refine_group([item],mode=mode,sigma=.12)[0]
        areas.append(Polygon(out["polygon"]).area)
    assert areas[0]==pytest.approx(8.,abs=.02)
    assert areas[1]>12.


def test_edge_response_and_height_only_from_observations():
    item = rectangle_item(width=256)
    obs = item["obs"]
    image = np.zeros((2,128,256,3),np.uint8)
    elevation = (.5 - (np.arange(128)+.5)/128)*np.pi
    band = np.abs(elevation[:,None]) < np.arctan(1.5/item["depth"][:,None,:])
    image[band] = 255
    # The depth prior is biased outward by three percent. Projected edges provide
    # separate evidence, with no floorplan or semantic labels passed to the fit.
    item["depth"] *= 1.03
    item["edges"] = fit.prepare(obs,image,[dict(camera_height_m=1.5)]*2)
    base = fit.refine_group([item],"point")[0]
    edge = fit.refine_group([item],"point",edge="real",edge_weight=.1)[0]
    shift = fit.refine_group([item],"point",edge="shift",edge_weight=.1)[0]
    assert all(t["status"]=="ok" for t in (base,edge,shift))
    assert Polygon(edge["polygon"]).area < Polygon(base["polygon"]).area
    assert not np.allclose(edge["polygon"],shift["polygon"])
    item["initial"]["height_m"] = 3.2
    refined = fit.refine_group([item],"point",edge="real",edge_weight=.1,optimize_height=True)[0]
    assert refined["height_m"] < 3.2
    item["initial"]["height_m"] = None
    assert fit.refine_group([item],"point",edge="real")[0]["status"]=="refinement_failed"
    assert fit.refine_group([item],"point")[0]["status"]=="ok"
