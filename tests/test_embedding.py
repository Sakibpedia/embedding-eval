import unittest

from embedding_eval import cosine, dot, nearest, norm, pairwise


class EmbeddingTests(unittest.TestCase):
    def test_dot_norm_cosine(self):
        self.assertEqual(dot([1, 2], [3, 4]), 11)
        self.assertEqual(norm([3, 4]), 5)
        self.assertEqual(cosine([1, 0], [0, 1]), 0.0)
        self.assertEqual(cosine([1, 0], [1, 0]), 1.0)

    def test_zero_vector(self):
        self.assertEqual(cosine([0, 0], [1, 1]), 0.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            dot([1], [1, 2])

    def test_nearest_and_pairwise(self):
        vectors = {"a": [1, 0], "b": [0.9, 0.1], "c": [0, 1]}
        self.assertEqual(nearest([1, 0], vectors, 2)[0][0], "a")
        self.assertEqual(len(pairwise(vectors)), 3)


if __name__ == "__main__":
    unittest.main()
