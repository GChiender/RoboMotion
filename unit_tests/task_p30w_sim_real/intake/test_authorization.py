"""Only local synthetic sealed pairs. No decoding or actual recording directories."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "seal"))
import pair
import seal_session as seal
import test_pair
from authorization import verify_pair


class Authorization(unittest.TestCase):
    # Use the project's original pair fixture writer, but stay in intake's temporary directory.
    record = test_pair.Pair.record

    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.root = self.home / "recordings"
        self.root.mkdir(mode=0o700)
        root = patch.object(seal, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        self.a = self.record(1, 100)
        self.b = self.record(2, 300)

    def test_two_checks_bind_only_calibration_without_inflation(self):
        manifest = json.loads(self.a[1].read_bytes())
        expected = dict(
            session=str(self.root/self.a[0]), capture_id="1"*32,
            sha256={k:v["sha256"] for k,v in manifest["files"].items()},
            calibration_sha256=self.a[2], blind_sha256=self.b[2])
        with patch("gzip.GzipFile", side_effect=AssertionError("must not inflate")), \
             patch.object(pair, "check_pair", wraps=pair.check_pair) as check:
            self.assertEqual(verify_pair(self.a, self.b), expected)
            self.assertEqual(verify_pair(list(self.a), list(self.b)), expected)
            self.assertEqual(check.call_count, 2)

    def test_reversal_and_reuse(self):
        for a,b in ((self.b,self.a), (self.a,self.a)):
            with self.subTest(name=a[0]), self.assertRaises(ValueError):
                verify_pair(a,b)

    def test_legacy_names_in_either_role_never_opened(self):
        names = ("步控_20261211T092739_087264209Z", "步控_20261212T020144_818778464Z",
                 "步控_20261212T022002_376950376Z")
        with patch.object(pair, "check_pair", side_effect=AssertionError("unexpected verification")):
            for name in names:
                fake = (name, *self.a[1:])
                for a,b in ((fake,self.b),(self.a,fake)):
                    with self.subTest(name=name), self.assertRaises(ValueError):
                        verify_pair(a,b)

    def test_previously_used_capture_id_under_new_name(self):
        old = self.record(3, 600, capture_id="30296c7b8cda44bfb0418b586a2fd281")
        with self.assertRaises(ValueError):
            verify_pair(self.a,old)

    def test_missing_digest_never_creates_seal(self):
        absent = self.home / "never-create.json"
        with patch.object(pair, "check_pair", side_effect=AssertionError("bad input reached pair")):
            for invalid in [None, "", "g"*64, "e"*63]:
                for a,b in (((self.a[0],absent,invalid),self.b),(self.a,(self.b[0],absent,invalid))):
                    with self.subTest(digest=invalid), self.assertRaises(ValueError):
                        verify_pair(a,b)
        self.assertFalse(absent.exists())

    def test_wrong_external_hash(self):
        for a,b in (((*self.a[:2],"f"*64),self.b),(self.a,(*self.b[:2],"e"*64))):
            with self.subTest(name=a[0]), self.assertRaises(ValueError):
                verify_pair(a,b)

    def test_second_check_rejects_calibration_change(self):
        verify_pair(self.a,self.b)
        (self.root/self.a[0]/"raw/000001.jsonl.gz").write_bytes(b"altered")
        with self.assertRaises(ValueError):
            verify_pair(self.a,self.b)

    def test_second_check_rejects_blind_change(self):
        verify_pair(self.a,self.b)
        (self.root/self.b[0]/"raw/000001.jsonl.gz").write_bytes(b"altered")
        with self.assertRaises(ValueError):
            verify_pair(self.a,self.b)

    def test_manifest_swap_between_check_and_binding(self):
        original = pair.check_pair
        def swapped(root,a,b):
            result = original(root,a,b)
            a[1].write_bytes(b[1].read_bytes())
            return result
        with patch.object(pair, "check_pair", side_effect=swapped):
            with self.assertRaises(ValueError):
                verify_pair(self.a,self.b)

    def test_all_development_ids_under_new_names_in_both_roles(self):
        later = self.record(6, 1200)
        for i, capture_id in enumerate(("30296c7b8cda44bfb0418b586a2fd281",
                                        "9568ad8d6962449f965d3e1b2a1836e9",
                                        "2de55b108fce4a01a1c92836c11f00aa"), 3):
            old = self.record(i, 200*i, capture_id=capture_id)
            for a,b in ((self.a,old), (old,later)):
                with self.subTest(slot=i), self.assertRaises(ValueError):
                    verify_pair(a,b)

    def test_optional_marker_hash_bound_without_reading_blind_metadata_into_result(self):
        (self.root/self.a[0]/"markers.jsonl").write_bytes(b'{}\n')
        path = self.home/"with-markers.json"
        digest = seal.process(self.root, self.a[0], path, None)
        result = verify_pair((self.a[0],str(path),digest),self.b)
        self.assertEqual(result["sha256"]["markers.jsonl"],
                         json.loads(path.read_bytes())["files"]["markers.jsonl"]["sha256"])
        self.assertNotIn(self.b[0], json.dumps(result, ensure_ascii=False))

    def test_invalid_spec_never_touches_io(self):
        with patch.object(pair, "check_pair", side_effect=AssertionError("unexpected IO")):
            for spec in (None, (), self.b[:2], (*self.a,"extra"), (self.a[0],None,self.a[2])):
                with self.subTest(spec=type(spec)), self.assertRaises(ValueError):
                    verify_pair(self.a,spec)
