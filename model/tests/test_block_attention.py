import unittest
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from omni_reason.block_attention import block_attention, rectangular_groups


class BlockAttentionTests(unittest.TestCase):
    def batch(self):
        mask = torch.zeros(1,1,12,12,dtype=torch.bool)
        mask[:,:,:3,:3]=True
        mask[:,:,3:6,3:6]=True
        mask[:,:,6:,:]=True
        return SimpleNamespace(attention_mask=mask,tokens=torch.zeros(1,12,4))

    def test_rectangles_preserve_mask_and_restore(self):
        batch=self.batch()
        original=object()
        attn=SimpleNamespace(attend=original)
        model=SimpleNamespace(blocks=[SimpleNamespace(attn=attn)])
        q,k,v=(torch.randn(1,2,12,8) for _ in range(3))
        expected=F.scaled_dot_product_attention(q,k,v,attn_mask=batch.attention_mask)
        with block_attention(model,batch):
            actual=attn.attend(q,k,v,mask=batch.attention_mask)
            torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
            target=attn.attend(q[:,:,6:],k,v)
            torch.testing.assert_close(target,F.scaled_dot_product_attention(q[:,:,6:],k,v))
        self.assertIs(attn.attend,original)

    def test_rejects_holes(self):
        batch=self.batch();batch.attention_mask[:,:,0,1]=False
        with self.assertRaises(ValueError):rectangular_groups(batch)

    def test_rejects_empty_rows(self):
        batch=self.batch();batch.attention_mask[:,:,0,:]=False
        with self.assertRaises(ValueError):rectangular_groups(batch)

    def test_rejects_multi_sample(self):
        batch=self.batch();batch.attention_mask=batch.attention_mask.repeat(2,1,1,1)
        with self.assertRaises(ValueError):rectangular_groups(batch)
