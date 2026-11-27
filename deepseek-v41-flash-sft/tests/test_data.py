import unittest

from reference.data import encode_chat, validated


def render(messages, **_):
    return "".join("U" + m["content"] + "A" if m["role"] == "user" else m["content"] + "!" for m in messages)


def tokenize(text, **_):
    return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class DataTest(unittest.TestCase):
    def test_multiturn_supervision(self):
        messages = [dict(role=r, content=c) for r, c in zip(["user", "assistant"] * 2, "pqrs")]
        row = validated(encode_chat(messages, render, tokenize, 100), 256)
        self.assertEqual(row["labels"], [-100, -100, -100, 113, 33, -100, -100, -100, 115, 33])
        self.assertIsNone(encode_chat(messages, render, tokenize, 3))

    def test_reject_shifted_labels(self):
        with self.assertRaises(ValueError):
            validated({"input_ids": [2, 3], "labels": [3, -100]}, 10)
