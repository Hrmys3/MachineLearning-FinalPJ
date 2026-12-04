"""Regression checks for same-index targets and episode-local padding."""
import unittest
import numpy as np
from mlpj.pusht.pusht2d.data import SplitData


class ChunkTests(unittest.TestCase):
    def setUp(self):
        self.data=SplitData.__new__(SplitData)
        self.data.chunk=4
        self.data.table=[(7,0),(7,1),(7,2),(9,0),(9,1)]
        self.data.episodes={7:(np.zeros((3,96,96,3),dtype=np.uint8),np.zeros((3,2),dtype=np.float32),np.array([[10,11],[20,21],[30,31]],dtype=np.float32)),
            9:(np.zeros((2,96,96,3),dtype=np.uint8),np.zeros((2,2),dtype=np.float32),np.array([[90,91],[99,100]],dtype=np.float32))}

    def test_chunk_does_not_cross_episode(self):
        b=self.data.batch([1,3],device='cpu')
        self.assertEqual(b['action'][0].tolist(),[[20,21],[30,31],[30,31],[30,31]])
        self.assertEqual(b['action_is_pad'][0].tolist(),[False,False,True,True])
        self.assertEqual(b['action'][1,0].tolist(),[90,91])

    def test_last_frame_remains_real_supervision(self):
        b=self.data.batch([2],device='cpu')
        self.assertEqual(b['action_is_pad'][0].tolist(),[False,True,True,True])
        self.assertEqual(b['action'][0,0].tolist(),[30,31])
        self.assertEqual(tuple(b['observation.image'].shape),(1,3,96,96))

    def test_no_heldout_loading(self):
        with self.assertRaises(ValueError):SplitData({},'heldout')


if __name__=='__main__':unittest.main()
