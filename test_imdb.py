"""Run both embedding configurations with temporary local fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch


class NotebookTests(unittest.TestCase):
    def test_embedding_variants(self):
        torch.set_num_threads(1)
        notebook = Path(__file__).with_name('experiment.ipynb')
        cells = json.loads(notebook.read_text(encoding='utf-8'))['cells']
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ('train', 'test'):
                for label in ('pos', 'neg'):
                    directory = root / 'data/aclImdb' / split / label
                    directory.mkdir(parents=True)
                    for i in range(8):
                        review = f'{split}only movie {label} {i}'
                        (directory / f'{i}.txt').write_text(review, encoding='utf-8')
            glove = root / 'data/glove/glove.6B.300d.txt'
            glove.parent.mkdir()
            glove.write_text('movie ' + ' '.join(['0.1'] * 300), encoding='utf-8')
            for pretrained in (False, True):
                with self.subTest(glove=pretrained):
                    scope = {'root': root, 'use_vectors': pretrained}
                    for cell in cells:
                        if cell['cell_type'] != 'code':
                            continue
                        code = ''.join(cell['source']).replace("Path('runs')", "root / 'runs'")
                        code = code.replace("Path('data/", "Path(root, 'data/")
                        code = code.replace('USE_GLOVE = False', 'USE_GLOVE = use_vectors')
                        code = code.replace('20, 64, 400', '1, 8, 16')
                        with patch.object(torch.cuda, 'is_available', return_value=False):
                            exec(compile(code, str(notebook), 'exec'), scope)
                    self.assertEqual(scope['USE_GLOVE'], pretrained)
                    self.assertEqual(scope['EPOCHS'], 1)
                    self.assertNotIn('testonly', scope['vocab'])
                    self.assertEqual(scope['encode']('testonly')[:2], [1, 0])
                    self.assertEqual(len(scope['encode']('movie ' * 24)), 16)
                    self.assertEqual(scope['tokenize']("I<br />CAN'T"), ['i', "can't"])
                    self.assertEqual(float(scope['model'].embedding.weight[0].detach().abs().sum()), 0.0)
                    self.assertIn(scope['predict_sentiment']('A fine movie'), ('negative', 'positive'))
                    with self.assertRaises(ValueError):
                        scope['predict_sentiment']('...')
                    model = scope['model']
                    with torch.inference_mode():
                        empty = torch.zeros((1, 16), dtype=torch.long)
                        torch.testing.assert_close(model(empty)[0], model.fc.bias)
                    checkpoint = scope['checkpoint']
                    vocab = json.loads(checkpoint.with_suffix('.json').read_text(encoding='utf-8'))
                    self.assertEqual(scope['vocab'], vocab)
                    self.assertTrue(checkpoint.is_file())
                    if pretrained:
                        row = scope['vectors'][vocab['movie']]
                        self.assertEqual(tuple(row.shape), (300,))
                        self.assertTrue(torch.isfinite(row).all())
                        for line in ('movie 0.1', 'movie ' + 'nan ' * 300):
                            glove.write_text(line, encoding='utf-8')
                            with self.assertRaisesRegex(ValueError, '300 finite'):
                                scope['load_glove'](glove, vocab)


if __name__ == '__main__':
    unittest.main()
