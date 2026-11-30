import unittest
import numpy as np
from qwen_alpha.data import asof_window,eligible_train_indices,exact_control_table,make_controls


class DataProperties(unittest.TestCase):
    def test_future_and_late_publication_are_invisible(self):
        x=np.ones((4,3,2));m=np.ones_like(x,dtype=bool)
        times=np.arange(4);available=np.broadcast_to(times[:,None,None],x.shape).copy()
        available[1,1,0]=5 # an old event published after cutoff
        before=asof_window(x,m,times,available,2)
        x[3]=1e12;x[1,1,0]=-999
        after=asof_window(x,m,times,available,2)
        np.testing.assert_array_equal(before.values,after.values)
        self.assertFalse(after.observed[1,1,0])

    def test_labels_do_not_cross_validation_cut(self):
        decision=np.arange(10);end=decision+3
        selected=eligible_train_indices(decision,end,7)
        np.testing.assert_array_equal(selected,np.array([0,1,2,3]))

    def test_unmatured_label_is_excluded_even_if_interval_ended(self):
        selected=eligible_train_indices([0,1],[2,3],5,label_available_time=[7,4])
        np.testing.assert_array_equal(selected,np.array([1]))

    def test_exact_xor_has_zero_unimodal_information(self):
        table=exact_control_table()
        for column in (0,1):
            for bit in (0,1):
                self.assertEqual(table[table[:,column]==bit,2].mean(),.5)
        np.testing.assert_array_equal(table[:,0]^table[:,1],table[:,2])

    def test_synthetic_control_seed_is_reproducible(self):
        a=make_controls(8,8,4,2,seed=13);b=make_controls(8,8,4,2,seed=13)
        for key in a: np.testing.assert_array_equal(a[key],b[key])

    def test_source_containment_signal_is_derived_from_market(self):
        batch = make_controls(64, 4, 3, 2, seed=17, task="source_containment")
        bits = batch["market"][..., :2] > 0
        derived = bits[..., 0] ^ bits[..., 1]
        np.testing.assert_array_equal(derived, batch["alpha"] > 0)
        np.testing.assert_array_equal(derived[:, 0, 0], batch["labels"])


if __name__=="__main__": unittest.main()

