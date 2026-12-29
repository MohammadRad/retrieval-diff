import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from retrieval_diff import compare, main, read_rows, score


class Scores(unittest.TestCase):
    def test_partial(self):
        result = score(["a", "b"], ["z", "a", "b"], 2)
        self.assertEqual(result["recall"], .5)
        self.assertEqual(result["mrr"], .5)
        self.assertAlmostEqual(result["ndcg"], 1 / (math.log2(3) + 1))

    def test_ideal_truncated(self):
        result = score(["a", "b"], ["b"], 1)
        self.assertEqual(result["ndcg"], 1)
        self.assertEqual(result["recall"], .5)

    def test_empty(self):
        self.assertEqual(sum(score(["a"], [], 3).values()), 0)

    def test_rank_change(self):
        diff = compare({"q": ["a"]}, {"q": ["a"]}, {"q": ["x", "a"]}, 2, 0, 0)
        self.assertEqual(diff["failures"], ["mrr", "ndcg"])

    def test_boundary(self):
        diff = compare({"q": ["a"]}, {"q": ["a"]}, {"q": ["x", "a"]}, 2, .5, 0)
        self.assertFalse(diff["failures"])

    def test_missing_query(self):
        with self.assertRaises(ValueError):
            compare({"q": ["a"]}, {"q": []}, {}, 1, 0, 0)


class Inputs(unittest.TestCase):
    def check_bad(self, text, field="ranked"):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_rows(path, field)

    def test_duplicate_key(self):
        self.check_bad('{"query_id":"x","ranked":[],"ranked":[]}')

    def test_duplicate_query(self):
        self.check_bad('{"query_id":"x","ranked":[]}\n' * 2)

    def test_duplicate_document(self):
        self.check_bad('{"query_id":"x","ranked":["a","a"]}')

    def test_empty_truth(self):
        self.check_bad('{"query_id":"x","relevant":[]}', "relevant")

    def test_bad_rows(self):
        for row in ["", "{", "null", '{"query_id":1,"ranked":[]}',
                    '{"query_id":"x","ranked":[null]}', '{"query_id":"x","ranked":[" "]}']:
            with self.subTest(row=row):
                self.check_bad(row)


class Command(unittest.TestCase):
    def invoke(self, *options):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(["labels.jsonl", "baseline.jsonl", "candidate.jsonl", *options])
        return code, output.getvalue()

    def test_hidden_regression(self):
        code, raw = self.invoke("--json")
        result = json.loads(raw)
        self.assertEqual(code, 1)
        self.assertGreater(result["metrics"]["recall"]["delta"], 0)
        self.assertEqual(result["failures"], ["lost_hits"])
        self.assertEqual([q["query_id"] for q in result["queries"] if q["lost_hit"]], ["billing"])

    def test_budget(self):
        code, raw = self.invoke("--max-lost", "1")
        self.assertEqual(code, 0)
        self.assertIn("PASS", raw)
        self.assertNotIn("billing", raw)

    def test_malformed_options(self):
        for args in [("-k", "0"), ("--max-drop", "nan"), ("--max-lost", "-1")]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                self.invoke(*args)
            self.assertEqual(exc.exception.code, 2)

    def test_wrong_schema(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(["baseline.jsonl"] * 3), 2)
