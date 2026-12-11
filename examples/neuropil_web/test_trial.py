import base64
import json
import unittest
from unittest.mock import patch

import numpy as np
import tensorstore as ts

import server
from gaps import suggest_gaps


class TrialTest(unittest.TestCase):
    def test_tiles_preserve_coordinates_and_edges(self):
        raw = np.arange(135 * 8 * 131, dtype='uint8').reshape(135, 8, 131, 1)
        vol = ts.array(raw)[ts.d[:3].translate_to[10, 12, 14]]
        with patch.object(server, 'volume', return_value=vol):
            np.testing.assert_array_equal(server.tile('XY', 12, 1, 0), raw[128:, :, 12, 0].T)
            np.testing.assert_array_equal(server.tile('XZ', 4, 0, 1), raw[:128, 4, 128:, 0].T)
            np.testing.assert_array_equal(server.tile('YZ', 3, 1, 0), raw[3, :, 2::-1, 0])
            with self.assertRaises(ValueError):
                server.tile('XY', 131, 0, 0)

    def test_reviewed_gaps_and_border(self):
        p = np.full((8, 8), 250, dtype='uint8')
        p[0, 0] = p[3:5, 3:5] = 112
        labels = np.zeros_like(p)
        def gap():
            return np.frombuffer(suggest_gaps(p.ravel(), labels.ravel(), 8, 8), np.uint8).reshape(8, 8)
        self.assertEqual(gap().sum(), 4)
        labels[4, 4] = 2
        self.assertEqual(gap().sum(), 0)

    def test_provider_paints_only_unreviewed_pixels(self):
        raw = np.full((8, 8), 100, dtype='uint8')
        labels = np.zeros_like(raw)
        labels[3, 3] = 2
        reason = "Inspect the enclosed region"
        response = {"reason": reason, "strokes": [{"label":"neuropil","points":[[2,3],[5,3]]}]}
        from io import BytesIO
        reply = BytesIO(json.dumps({"choices":[{"message":{"content":json.dumps(response)}}]}).encode())
        encode = lambda a: base64.b64encode(a.tobytes()).decode()
        with patch.object(server,'volume',return_value=ts.array(raw.T[:, :, None, None])), \
             patch.object(server,'ENDPOINT','https://test.invalid/v1/chat/completions'), \
             patch.object(server,'MODEL','test-vlm'), patch.object(server,'urlopen',return_value=reply):
            result = server.proposal(dict(tile=['XY',0,0,0],mode='judge',probability=encode(raw),labels=encode(labels)))
        mask = np.frombuffer(base64.b64decode(result['draft']),np.uint8).reshape(raw.shape)
        self.assertEqual(mask[3,2],1)
        self.assertEqual(mask[3,3],0)
        self.assertEqual(result['reason'],reason)
        response['strokes'][0]['points']=[[15,3]]
        with self.assertRaises(ValueError):
            server.rasterize(response,labels)


if __name__ == '__main__':
    unittest.main()
