"""Integration tests for model-facing VxBackend, run with unittest or pytest."""
import unittest
import numpy as np
from kernels.backend import VxBackend
from glm_vx.backend import NumpyBackend


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vx = VxBackend()
        cls.ref = NumpyBackend()

    def test_model_operations(self):
        rng = np.random.default_rng(531)
        x = rng.normal(size=32).astype(np.float32)
        w = rng.normal(size=(13,32)).astype(np.float32)
        for name, args in [('matvec',(w,x)), ('rmsnorm',(x,x+1,1e-5)),
                           
                           ('softmax',(x.reshape(2,16),)), ('swiglu',(x,x+0.5))]:
            with self.subTest(name=name):
                np.testing.assert_allclose(getattr(self.vx,name)(*args),
                                           getattr(self.ref,name)(*args),rtol=3e-5,atol=3e-5)
        args=(x,x[::-1],8,2.5)
        actual, expected=self.vx.route(*args),self.ref.route(*args)
        np.testing.assert_array_equal(actual[0],expected[0])
        np.testing.assert_allclose(actual[1],expected[1],rtol=3e-5,atol=3e-5)

    def test_noncontiguous_and_batched(self):
        x=np.arange(64,dtype=np.float32).reshape(8,8)[:,::2]
        angles=20*8000000.0**(-np.arange(0,4,2,dtype=np.float32)/4)
        expected=np.concatenate((x[...,::2]*np.cos(angles)-x[...,1::2]*np.sin(angles),
                                 x[...,1::2]*np.cos(angles)+x[...,::2]*np.sin(angles)),axis=-1)
        np.testing.assert_allclose(self.vx.rope(x,20,8000000),expected,rtol=3e-5,atol=3e-5)
        out=self.vx.rmsnorm(x,np.ones(4,np.float32),1e-5)
        ref=x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-5)
        np.testing.assert_allclose(out,ref,rtol=3e-5,atol=3e-5)

    def test_rejects_unsafe_shapes(self):
        calls=[lambda:self.vx.matvec(np.ones((2,3)),np.ones(2)),
               lambda:self.vx.rope(np.ones(3),0,10000),
               lambda:self.vx.softmax([-np.inf,-np.inf]),
               lambda:self.vx.route([1,2],[0],1,2.5),
               lambda:self.vx.route([1,2],[0,0],3,2.5),
               lambda:self.vx.swiglu([1],[1,2])]
        for operation in calls:
            with self.assertRaises(ValueError): operation()

    def test_tiny_glm_forward_against_independent_oracle(self):
        from tests.test_model import tiny_fixture, expanded_batch_oracle
        from glm_vx.model import GlmMoeDsaModel
        config, weights=tiny_fixture()
        tokens=[1,7,2,11,4,3,16]
        expected,_=expanded_batch_oracle(config,weights,tokens)
        model=GlmMoeDsaModel(config,weights,self.vx)
        actual=model.prefill(tokens)
        np.testing.assert_allclose(actual,expected,rtol=4e-5,atol=4e-6)

    def test_optional_native_ops(self):
        rng=np.random.default_rng(532)
        x=rng.normal(size=(3,128)).astype(np.float32)
        w=rng.normal(size=128).astype(np.float32)
        bias=rng.normal(size=128).astype(np.float32)
        ref=(x.astype(float)-x.astype(float).mean(-1,keepdims=True))/np.sqrt(x.astype(float).var(-1,keepdims=True)+1e-6)*w+bias
        np.testing.assert_allclose(self.vx.layernorm(x,w,bias),ref,rtol=3e-5,atol=3e-5)
        scores=np.array([3,1,3,-2],np.float32)
        np.testing.assert_array_equal(self.vx.topk(scores,3),[0,2,1])
        self.assertEqual(self.vx.topk(scores,0).size,0)
        q=rng.normal(size=(4,128)).astype(np.float32)
        keys=rng.normal(size=(7,128)).astype(np.float32)
        weights=rng.normal(size=4).astype(np.float32)/2
        ref=weights.astype(float)@np.maximum(q.astype(float)@keys.astype(float).T/np.sqrt(128),0)
        np.testing.assert_allclose(self.vx.index_scores(q,keys,weights),ref,rtol=3e-5,atol=3e-5)
        with self.assertRaises(ValueError): self.vx.topk(scores,5)
        with self.assertRaises(ValueError): self.vx.index_scores(q,keys,weights[:2])

    def test_rope_cache_reuse_and_bounded_eviction(self):
        from kernels.backend import _cached_rope_coefficients
        _cached_rope_coefficients.cache_clear()
        x=np.arange(64,dtype=np.float32)
        expected=self.vx.rope(x,7,8000000)
        for _ in range(3):
            np.testing.assert_array_equal(self.vx.rope(x,7,8000000),expected)
        info=_cached_rope_coefficients.cache_info()
        self.assertEqual(info.misses,1)
        self.assertEqual(info.hits,3)
        for pos in range(140): self.vx.rope(x,pos,8000000)
        self.assertLessEqual(_cached_rope_coefficients.cache_info().currsize,128)
        np.testing.assert_array_equal(self.vx.rope(x,7,8000000),expected)
        before=_cached_rope_coefficients.cache_info()
        self.vx.rope(np.ones(4098,np.float32),7,8000000)
        self.assertEqual(_cached_rope_coefficients.cache_info(),before)
        cosine,sine=_cached_rope_coefficients(64,7.0,8000000.0)
        self.assertFalse(cosine.flags.writeable)
        self.assertFalse(sine.flags.writeable)

    def test_missing_library_is_failure(self):
        with self.assertRaises(RuntimeError):VxBackend('/nonexistent/libglm_vx.so')


def test_rope_rows_are_each_positions_coefficients_bitwise():
    # prefill_chunk's rows at once: each row the bits of _make_rope_coefficients at its position (GLM-5.3's rope
    # dim 64 and theta, other thetas and odd widths), across a 32K prompt and past it. No compiled kernels needed.
    from kernels.backend import _make_rope_coefficients,_rope_coefficient_rows
    for d,theta in ((64,1000000.0),(64,10000.0),(6,10000.0),(130,8000000.0)):
        positions=np.concatenate([np.arange(0,70),np.arange(30700,30740),[65535,131071,(1<<24)-1]])
        cosines,sines=_rope_coefficient_rows(d,positions,theta)
        for row,position in enumerate(positions):
            cosine,sine=_make_rope_coefficients(d,float(position),theta)
            np.testing.assert_array_equal(cosines[row].view(np.uint32),cosine.view(np.uint32),err_msg=f'cos d={d} at {position}')
            np.testing.assert_array_equal(sines[row].view(np.uint32),sine.view(np.uint32),err_msg=f'sin d={d} at {position}')

def test_rope_coefficients_are_float64_rounded_once():
    # Each inverse frequency is float32(pow(float32 theta, exponent)), and each cosine and sine float32(cos(angle))
    # of the float32 angle, with Python's math in float64: the table the Vx decode engine makes with correctly
    # rounded float32 powf, cosf and sinf (host/glm_decode). GLM-5.3's rope dim 64 and theta, across its 2**20
    # positions. (numpy's float32 power, cos and sin, used before, are not correctly rounded.)
    import math
    from kernels.backend import _make_rope_coefficients
    d,theta=64,8000000.0
    exponent=-np.arange(0,d,2,dtype=np.float32)/d
    inverse=np.array([math.pow(float(np.float32(theta)),float(e)) for e in exponent],np.float32)
    for position in (0,1,7,2047,2048,65535,300001,(1<<20)-1):
        angles=np.float32(position)*inverse
        cosine,sine=_make_rope_coefficients(d,float(position),theta)
        want_cos=np.array([math.cos(float(a)) for a in angles],np.float32)
        want_sin=np.array([math.sin(float(a)) for a in angles],np.float32)
        np.testing.assert_array_equal(cosine.view(np.uint32),want_cos.view(np.uint32),err_msg=f'cos at {position}')
        np.testing.assert_array_equal(sine.view(np.uint32),want_sin.view(np.uint32),err_msg=f'sin at {position}')

if __name__=='__main__':unittest.main()
