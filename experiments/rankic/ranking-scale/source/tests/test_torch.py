import importlib.util
import unittest
HAS_TORCH=importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS=importlib.util.find_spec("transformers") is not None
if HAS_TORCH:
    import torch
    from qwen_alpha.encoder import FinancialEncoder,EncoderConfig
    from qwen_alpha.data import make_controls
    from qwen_alpha.train import tensor_inputs


@unittest.skipUnless(HAS_TORCH,"torch not installed: neural properties UNTESTED")
class EncoderProperties(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(11)
        self.cfg=EncoderConfig(n_features=3,window=16,patch=4,width=32,heads=4,temporal_layers=1,latents=4)
        self.model=FinancialEncoder(self.cfg).eval()
        self.inputs=tensor_inputs(make_controls(2,16,5,3),"cpu")

    def test_asset_permutation_invariance(self):
        order=torch.tensor([3,0,4,1,2])
        shuffled={k:v[:,:,order] for k,v in self.inputs.items()}
        torch.testing.assert_close(self.model(**self.inputs),self.model(**shuffled),atol=1e-5,rtol=1e-5)

    def test_padding_assets_do_not_change_representation(self):
        padded={}
        for k,v in self.inputs.items():
            shape=list(v.shape);shape[2]=3
            fill=torch.randn(shape)*1e6 if v.is_floating_point() else torch.zeros(shape,dtype=v.dtype)
            padded[k]=torch.cat((v,fill),dim=2)
        torch.testing.assert_close(self.model(**self.inputs),self.model(**padded),atol=1e-5,rtol=1e-5)

    def test_missing_nan_and_zero_are_equivalent(self):
        masked={k:v.clone() for k,v in self.inputs.items()}
        masked["observed"][:,5,1,2]=False
        masked["market"][:,5,1,2]=float("nan")
        a=self.model(**masked)
        masked["market"][:,5,1,2]=0
        torch.testing.assert_close(a,self.model(**masked),atol=0,rtol=0)

    def test_all_missing_sample_has_canonical_output(self):
        empty={k:v.clone() for k,v in self.inputs.items()}
        empty["observed"].zero_();empty["alpha_observed"].zero_()
        torch.testing.assert_close(self.model(**empty),torch.zeros(2,4,32),atol=0,rtol=0)

    @unittest.skipUnless(HAS_TRANSFORMERS,"transformers missing: Qwen autograd UNTESTED")
    def test_frozen_tiny_qwen_passes_gradient_to_projector(self):
        from qwen_alpha.backbone import FrozenBackboneClassifier,tiny_random_qwen
        backbone,ids=tiny_random_qwen()
        model=FrozenBackboneClassifier(self.model,backbone,ids)
        loss=model(**self.inputs).square().sum();loss.backward()
        grads=[p.grad for p in model.projector.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
        self.assertGreater(sum(float(g.abs().sum()) for g in grads),0)
        self.assertTrue(all(p.grad is None for p in backbone.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.encoder.parameters()))


if __name__=="__main__": unittest.main()
