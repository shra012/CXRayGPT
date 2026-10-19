"""Experiment 3 perturbations (xraybench.perturbations): synthetic images and prompts only, CPU."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from xraybench import LABEL_COLUMNS, LABELS
from xraybench import perturbations as pt

try:
    import torch  # noqa: F401
    import torchvision  # noqa: F401
    from PIL import Image
    HAVE_TV = True
except ImportError:  # pragma: no cover
    HAVE_TV = False


def _img(h=96, w=80, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(h, w), dtype=np.uint8)


class SeedingTests(unittest.TestCase):
    def test_rng_for_is_deterministic_and_key_specific(self):
        a = pt.rng_for(20261015, "noise", "123").random(5)
        b = pt.rng_for(20261015, "noise", "123").random(5)
        c = pt.rng_for(20261015, "noise", "124").random(5)
        d = pt.rng_for(20261016, "noise", "123").random(5)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(a, c))
        self.assertFalse(np.allclose(a, d))


@unittest.skipUnless(HAVE_TV, "torchvision / PIL not installed")
class P6TransformTests(unittest.TestCase):
    def test_array_path_is_bit_identical_to_the_p6_path_transform(self):
        from xraybench import visual_backbone as vb

        self.assertEqual(pt.CLIP_MEAN, vb.CLIP_MEAN)
        self.assertEqual(pt.CLIP_STD, vb.CLIP_STD)
        self.assertEqual(pt.P6_SIZE, vb.IMAGE_SIZE)
        with tempfile.TemporaryDirectory() as d:
            for name in vb.TRANSFORMS:
                path = Path(d) / "x.jpg"
                Image.fromarray(_img(300, 241, 3), mode="L").save(path, quality=90)
                ref = vb.build_image_transform(name)(path)
                got = pt.p6_tensor(pt.load_stored_gray(path), name)
                self.assertTrue(torch.equal(ref, got), name)

    def test_load_stored_gray_refuses_rgb(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rgb.jpg"
            Image.fromarray(np.zeros((10, 10, 3), np.uint8), mode="RGB").save(path)
            with self.assertRaises(ValueError):
                pt.load_stored_gray(path)

    def test_constant_image_stays_constant_through_the_transform(self):
        a = pt.p6_tensor(pt.blank_image((1024, 1024), 120.4))
        b = pt.p6_tensor(pt.blank_image((1024, 850), 120.4))
        self.assertTrue(torch.allclose(a, b))
        self.assertLess(float(a[0].std()), 1e-6)


class GlobalPerturbationTests(unittest.TestCase):
    def test_blank(self):
        b = pt.blank_image((5, 7), 127.6)
        self.assertEqual(b.dtype, np.uint8)
        self.assertEqual(b.shape, (5, 7))
        self.assertTrue((b == 128).all())
        self.assertTrue((pt.blank_image((2, 2), 400) == 255).all())

    def test_noise_seeded_per_study_and_clipped(self):
        a = pt.noise_image((200, 300), 120.0, 60.0, seed=20261015, study_id="s1")
        b = pt.noise_image((200, 300), 120.0, 60.0, seed=20261015, study_id="s1")
        c = pt.noise_image((200, 300), 120.0, 60.0, seed=20261015, study_id="s2")
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(a.dtype, np.uint8)
        self.assertAlmostEqual(float(a.mean()), 120.0, delta=2.0)
        self.assertAlmostEqual(float(a.std()), 58.0, delta=4.0)    # clipping shrinks the SD slightly
        with self.assertRaises(ValueError):
            pt.noise_image((2, 2), 1, -1, seed=1, study_id="x")


class BoxTests(unittest.TestCase):
    def test_map_box_per_axis_scale_and_padding(self):
        # original 2500 (w) x 3000 (h) -> stored 853 x 1024
        r = pt.map_box(100, 300, 500, 600, (2500, 3000), (853, 1024))
        self.assertAlmostEqual(r[0], 100 * 853 / 2500)
        self.assertAlmostEqual(r[3], 900 * 1024 / 3000)
        p = pt.map_box(100, 300, 500, 600, (2500, 3000), (853, 1024), pad_frac=0.05)
        w = 500 * 853 / 2500
        self.assertAlmostEqual(p[0], r[0] - 0.05 * w)
        self.assertAlmostEqual(p[2], r[2] + 0.05 * w)
        rect = pt.to_int_rect(p, (1024, 853))
        self.assertTrue(rect[0] <= p[0] and rect[2] >= p[2] - 1e-9)
        with self.assertRaises(ValueError):
            pt.map_box(0, 0, 0, 5, (10, 10), (10, 10))

    def test_to_int_rect_clips(self):
        self.assertEqual(pt.to_int_rect((-3.2, -1, 12.1, 4.5), (10, 10)), (0, 0, 10, 5))
        with self.assertRaises(ValueError):
            pt.to_int_rect((11, 11, 12, 12), (10, 10))

    def test_check_box_geometry(self):
        s = pt.check_box_geometry((2500, 3000), (2500, 3000), (853, 1024))
        self.assertAlmostEqual(s["scale_x"], 853 / 2500)
        with self.assertRaises(ValueError):
            pt.check_box_geometry((2500, 3001), (2500, 3000), (853, 1024))
        with self.assertRaises(ValueError):
            pt.check_box_geometry((2500, 3000), (2500, 3000), (853, 1000))
        with self.assertRaises(ValueError):
            pt.check_box_geometry((2500, 3000), (2500, 3000), (700, 1024))

    def test_relevant_rects_union_mask(self):
        boxes = [{"x": 10, "y": 10, "w": 20, "h": 20}, {"x": 25, "y": 25, "w": 10, "h": 10}]
        rects = pt.relevant_rects(boxes, (100, 100), (100, 100), (100, 100), pad_frac=0.0)
        self.assertEqual(rects, [(10, 10, 30, 30), (25, 25, 35, 35)])
        m = pt.rects_mask(rects, (100, 100))
        self.assertEqual(int(m.sum()), 400 + 100 - 25)


class OcclusionTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[0:400, 0:300]
        self.img = ((x + y) % 256).astype(np.uint8)
        self.rel = [(120, 150, 170, 210)]
        self.excl = [(110, 140, 180, 220)]

    def test_irrelevant_match_rules(self):
        m = pt.match_irrelevant(self.img, self.rel, self.excl, seed=20261015, key="s|Cardiomegaly")
        self.assertTrue(m.ok)
        H, W = self.img.shape
        for r in m.rects:
            self.assertGreaterEqual(r[0], int(np.ceil(0.1 * W)))
            self.assertGreaterEqual(r[1], int(np.ceil(0.1 * H)))
            self.assertLessEqual(r[2], int(np.floor(0.9 * W)))
            self.assertLessEqual(r[3], int(np.floor(0.9 * H)))
            for e in self.excl:
                self.assertFalse(pt._intersects(r, e))
        # same shape (a pure translation)
        self.assertEqual(m.rects, pt.shift_rects(self.rel, m.dx, m.dy))
        self.assertAlmostEqual(m.abs_intensity_diff, abs(m.irrelevant_mean - m.relevant_mean), places=9)
        m2 = pt.match_irrelevant(self.img, self.rel, self.excl, seed=20261015, key="s|Cardiomegaly")
        self.assertEqual((m.dx, m.dy), (m2.dx, m2.dy))
        self.assertGreater(m.n_valid, 0)
        self.assertLessEqual(m.n_valid, pt.N_CANDIDATES)

    def test_irrelevant_match_is_the_closest_intensity_candidate(self):
        rng = pt.rng_for(7, "occlusion_irrelevant", "k", 0)
        m = pt.match_irrelevant(self.img, self.rel, self.excl, seed=7, key="k", n_candidates=50)
        H, W = self.img.shape
        bw, bh = 50, 60
        cx = rng.integers(30, 270 - bw + 1, size=50)
        cy = rng.integers(40, 360 - bh + 1, size=50)
        diffs = []
        for x, y in zip(cx, cy):
            cand = (int(x), int(y), int(x) + bw, int(y) + bh)
            if pt._intersects(cand, self.excl[0]):
                continue
            diffs.append(abs(float(self.img[y:y + bh, x:x + bw].mean()) - m.relevant_mean))
        self.assertAlmostEqual(m.abs_intensity_diff, min(diffs), places=9)

    def test_components_are_translated_separately(self):
        rel = [(40, 60, 60, 90), (55, 80, 70, 100), (200, 60, 230, 100)]     # two overlapping + one apart
        comps = pt.components(rel)
        self.assertEqual(len(comps), 2)
        self.assertEqual(sorted(len(c) for c in comps), [1, 2])
        excl = [(r[0] - 3, r[1] - 3, r[2] + 3, r[3] + 3) for r in rel]
        m = pt.match_irrelevant(self.img, rel, excl, seed=3, key="bilateral")
        self.assertTrue(m.ok)
        self.assertEqual(len(m.offsets), 2)
        self.assertEqual(int(pt.rects_mask(m.rects, self.img.shape).sum()), int(pt.rects_mask(rel, self.img.shape).sum()))
        for a in m.rects:
            for e in excl:
                self.assertFalse(pt._intersects(a, e))
        # the overlapping pair moved together (same offset for both of its rectangles)
        big = [c for c in comps if len(c) == 2][0]
        moved = [r for r in m.rects if (r[2] - r[0], r[3] - r[1]) in {(b[2] - b[0], b[3] - b[1]) for b in big}]
        self.assertEqual(len({(r[0] - b[0], r[1] - b[1]) for r, b in zip(moved, big)}), 1)

    def test_irrelevant_match_failures(self):
        big = [(0, 0, 290, 390)]
        self.assertFalse(pt.match_irrelevant(self.img, big, [], seed=1, key="a").ok)
        everything = [(0, 0, 300, 400)]
        m = pt.match_irrelevant(self.img, self.rel, everything, seed=1, key="a")
        self.assertFalse(m.ok)
        self.assertEqual(m.n_valid, 0)

    def test_mean_fill_changes_only_the_region(self):
        out = pt.occlude(self.img, self.rel, "mean")
        mask = pt.rects_mask(self.rel, self.img.shape)
        np.testing.assert_array_equal(out[~mask], self.img[~mask])
        self.assertTrue((out[mask] == np.uint8(round(float(self.img.mean())))).all())
        out2 = pt.occlude(self.img, self.rel, "mean", fill_value=3.0)
        self.assertTrue((out2[mask] == 3).all())

    def test_blur_fill_changes_only_the_region(self):
        out = pt.occlude(self.img, self.rel, "blur")
        mask = pt.rects_mask(self.rel, self.img.shape)
        np.testing.assert_array_equal(out[~mask], self.img[~mask])
        self.assertLess(float(np.abs(np.diff(out[mask].reshape(60, 50).astype(float), axis=1)).mean()),
                        float(np.abs(np.diff(self.img[mask].reshape(60, 50).astype(float), axis=1)).mean()))
        with self.assertRaises(ValueError):
            pt.occlude(self.img, self.rel, "inpaint")

    def test_apply_spec_round_trip(self):
        spec = pt.ImageSpec("OCC|s|c|OR|mean", "occlusion", "s", {"rects": [list(self.rel[0])], "fill": "mean",
                                                                   "fill_value": 10.0})
        np.testing.assert_array_equal(pt.apply_spec(spec, self.img), pt.occlude(self.img, self.rel, "mean", 10.0))
        nspec = pt.ImageSpec("noise|s", "noise", "s", {"mean": 100, "sd": 10, "seed": 5, "shape": [20, 30]})
        np.testing.assert_array_equal(pt.apply_spec(nspec, None),
                                      pt.noise_image((20, 30), 100, 10, seed=5, study_id="s"))
        bspec = pt.ImageSpec("B", "blank", "", {"value": 99.0, "shape": [4, 4]})
        self.assertTrue((pt.apply_spec(bspec, None) == 99).all())
        with self.assertRaises(ValueError):
            pt.apply_spec(pt.ImageSpec("x", "flip", "s", {}), self.img)

    def test_scale_rects(self):
        self.assertEqual(pt.scale_rects([(1, 2, 3, 4)], (10, 10), (10, 10)), [(1, 2, 3, 4)])
        self.assertEqual(pt.scale_rects([(1, 2, 3, 4)], (10, 10), (20, 20)), [(2, 4, 6, 8)])

    def test_synthetic_boxes_inside_window(self):
        for k in range(20):
            for b in pt.synthetic_boxes((1024, 850), seed=1, key=str(k)):
                self.assertGreaterEqual(b["x"], 0.15 * 850 - 1e-6)
                self.assertLessEqual(b["x"] + b["w"], 0.85 * 850 + 1e-6)
                self.assertLessEqual(b["y"] + b["h"], 0.85 * 1024 + 1e-6)


class FallbackChainTests(unittest.TestCase):
    """Amendment A-E3-1 (revised): 1 full-image intensity-matched search -> 2 contralateral mirror within the
    tolerance -> 3 two patches within the tolerance -> 4 excluded."""

    def setUp(self):
        y, x = np.mgrid[0:400, 0:300]
        self.img = ((x * 3 + y) % 256).astype(np.uint8)

    def test_level1_full_image_search_comes_first(self):
        rel = [(60, 120, 110, 180)]
        excl = [(55, 115, 115, 185)]                 # the mirror would also be valid; level 1 wins
        m = pt.match_irrelevant_chain(self.img, rel, excl, seed=1, key="k")
        self.assertEqual(m.level, "1")
        self.assertAlmostEqual(m.area_ratio, 1.0)
        self.assertAlmostEqual(m.abs_intensity_diff, abs(m.irrelevant_mean - m.relevant_mean))
        self.assertEqual(m.matched, m.abs_intensity_diff <= pt.INTENSITY_TOL)
        for r in m.rects:
            self.assertFalse(pt._intersects(r, excl[0]))
        self.assertEqual(m.rects, pt.match_irrelevant_chain(self.img, rel, excl, seed=1, key="k").rects)

    def _level2_setup(self, img):
        # free space only at the contralateral position: block everything except the mirror of rel
        rel = [(60, 120, 110, 180)]
        mir = pt.mirror_rects(rel, 300)[0]
        excl = [(0, 0, 300, mir[1]), (0, mir[3], 300, 400), (0, mir[1], mir[0], mir[3]), (mir[2], mir[1], 300, mir[3])]
        excl = [e for e in excl if e[2] > e[0] and e[3] > e[1]]
        return rel, mir, excl

    def test_level2_mirror_only_within_the_tolerance(self):
        flat = np.full((400, 300), 100, np.uint8)
        rel, mir, excl = self._level2_setup(flat)
        m = pt.match_irrelevant_chain(flat, rel, excl, seed=1, key="k")
        self.assertEqual(m.level, "2")
        self.assertEqual(m.rects, [mir])
        self.assertTrue(m.matched)
        bright = flat.copy()
        bright[mir[1]:mir[3], mir[0]:mir[2]] = 100 + int(pt.INTENSITY_TOL) + 5     # contralateral side brighter
        m2 = pt.match_irrelevant_chain(bright, rel, excl, seed=1, key="k")
        self.assertEqual(m2.level, "4")
        self.assertIn("2: mirror outside the intensity tolerance", m2.reason)

    def test_level3_two_patches_within_the_tolerance(self):
        # a 150 x 100 region; free space only in two 80-px horizontal bands -> no single translation fits;
        # the mirror overlaps its own dilated box
        flat = np.full((400, 300), 90, np.uint8)
        rel = [(75, 150, 225, 250)]
        excl = [(0, 80, 300, 320)]
        m = pt.match_irrelevant_chain(flat, rel, excl, seed=2, key="k")
        self.assertEqual(m.level, "3")
        self.assertEqual(len(m.rects), 2)
        self.assertFalse(pt._intersects(m.rects[0], m.rects[1]))
        self.assertAlmostEqual(m.area_ratio, 1.0, delta=0.02)
        for r in m.rects:
            self.assertFalse(pt._intersects(r, excl[0]))
        dark_bands = flat.copy()
        dark_bands[:80] = 10
        dark_bands[320:] = 10
        m2 = pt.match_irrelevant_chain(dark_bands, rel, excl, seed=2, key="k")
        self.assertEqual(m2.level, "4")
        self.assertIn("3: patches outside the intensity tolerance", m2.reason)

    def test_level4_excluded(self):
        m = pt.match_irrelevant_chain(self.img, [(75, 150, 225, 250)], [(0, 0, 300, 400)], seed=2, key="k")
        self.assertEqual(m.level, "4")
        self.assertFalse(m.ok)

    def test_mscxr_like_boxes(self):
        fr, n = [], []
        for k in range(2000):
            cat, other = pt.mscxr_like_boxes((1024, 900), seed=1, key=str(k))
            n.append(len(cat))
            fr += [b["w"] * b["h"] / (1024 * 900) for b in cat]
            for b in cat + other:
                self.assertTrue(0 <= b["x"] and b["x"] + b["w"] <= 900 + 1e-6)
        self.assertAlmostEqual(float(np.median(fr)), 0.066, delta=0.008)
        self.assertAlmostEqual(float(np.mean(n)), 1.34, delta=0.05)
        self.assertEqual(pt.mscxr_like_boxes((100, 100), seed=1, key="a"), pt.mscxr_like_boxes((100, 100), seed=1, key="a"))


class PromptTests(unittest.TestCase):
    def test_inject_remove_keep_canonical_order(self):
        self.assertEqual(pt.inject_label(["Pleural Effusion", "Atelectasis"], "Edema"),
                         ["Atelectasis", "Edema", "Pleural Effusion"])
        self.assertEqual(pt.remove_label(["Atelectasis", "Edema"], "Atelectasis"), ["Edema"])
        self.assertEqual(pt.none_labels(), [])
        with self.assertRaises(ValueError):
            pt.inject_label(["Edema"], "Edema")
        with self.assertRaises(ValueError):
            pt.remove_label(["Edema"], "Atelectasis")
        with self.assertRaises(ValueError):
            pt.ordered(["Not A Label"])

    def test_rendered_prompt_wording_unchanged(self):
        from xraybench.generator_prompts import load_template, render

        text, _ = load_template("label_injected")
        p = render(text, "label_injected", labels=pt.inject_label([], "Edema"))
        self.assertIn("Classifier predicts: Edema.", p.text)
        self.assertIn("Classifier predicts: none.", render(text, "label_injected", labels=pt.none_labels()).text)

    def _arrays(self):
        n = 3
        cb = np.full((n, 14), 2)          # CheXbert negative everywhere
        uz = np.zeros((n, 14), int)
        raw = np.full((n, 14), np.nan)
        p = np.full((n, 14), 0.1)
        thr = np.full(14, 0.5)
        member = np.zeros((3, n, 14), bool)
        return cb, uz, raw, p, thr, member

    def test_fp_rules(self):
        cb, uz, raw, p, thr, member = self._arrays()
        j = LABELS.index("Edema")
        k = pt.INJECTION_LABELS.index("Edema")
        self.assertTrue(pt.fp_eligible(cb, uz, raw, p, thr, member)[:, k].all())
        cb[0, j] = 3                      # uncertain in the reference report
        uz[1, j] = 1                      # CheXpert table positive
        raw[2, j] = -1                    # CheXpert uncertain
        e = pt.fp_eligible(cb, uz, raw, p, thr, member)
        self.assertFalse(e[:, k].any())
        cb, uz, raw, p, thr, member = self._arrays()
        p[0, j] = 0.6                     # C1 says positive
        member[2, 1, j] = True            # one seed's prompt already lists it
        raw[2, j] = 0                     # explicit negation is allowed
        e = pt.fp_eligible(cb, uz, raw, p, thr, member)
        self.assertEqual(e[:, k].tolist(), [False, False, True])
        self.assertTrue(pt.explicit_negation(raw)[2, k])
        self.assertEqual(e.shape, (3, 8))
        self.assertNotIn("No Finding", pt.INJECTION_LABELS)
        self.assertEqual(len(pt.INJECTION_LABELS), 8)

    def test_fn_and_cor_rules(self):
        cb, uz, raw, p, thr, member = self._arrays()
        j = LABELS.index("Cardiomegaly")
        k = pt.INJECTION_LABELS.index("Cardiomegaly")
        cb[:, j] = 1
        uz[:, j] = 1
        uz[2, j] = 0                      # table disagrees -> not a consensus positive
        member[:, 0, j] = True            # study 0: in every seed's prompt
        member[0, 1, j] = True            # study 1: in one seed only
        self.assertEqual(pt.fn_eligible(cb, uz, member)[:, k].tolist(), [True, False, False])
        self.assertEqual(pt.cor_eligible(cb, uz, member)[:, k].tolist(), [False, False, False])
        member[0, 1, j] = False
        self.assertEqual(pt.cor_eligible(cb, uz, member)[:, k].tolist(), [False, True, False])

    def test_balanced_draw(self):
        rng = np.random.default_rng(0)
        E = rng.random((400, 8)) < 0.5
        E[0] = False
        ids = [f"s{i}" for i in range(400)]
        d = pt.balanced_draw(E, ids, seed=20261015, tag="FP")
        self.assertEqual(d[0], -1)
        for i in range(1, 400):
            if E[i].any():
                self.assertTrue(E[i, d[i]])
        counts = np.bincount(d[d >= 0], minlength=8)
        self.assertLessEqual(counts.max() - counts.min(), 2)
        # order-invariant: permuting the input rows permutes the output identically
        perm = rng.permutation(400)
        d2 = pt.balanced_draw(E[perm], [ids[i] for i in perm], seed=20261015, tag="FP")
        np.testing.assert_array_equal(d2, d[perm])


class DonorTests(unittest.TestCase):
    def _frame(self, n_pat=30, per=3):
        rows = []
        rng = np.random.default_rng(1)
        for p in range(n_pat):
            for k in range(per):
                r = {"study_id": f"{p}_{k}", "subject_id": f"p{p}", "view_position": "AP" if k % 2 else "PA"}
                for j, c in enumerate(LABEL_COLUMNS):
                    r[c] = int(rng.random() < 0.15) if j < 3 else 0
                rows.append(r)
        return pd.DataFrame(rows)

    def test_shuffle_donors(self):
        f = self._frame()
        rec = f.iloc[::3]
        d = pt.shuffle_donors(rec, f, seed=20261015)
        subj = dict(zip(f["study_id"], f["subject_id"]))
        self.assertEqual(len(d), len(rec))
        self.assertTrue(d.is_unique)
        for r, dn in d.items():
            self.assertNotEqual(subj[r], subj[dn])
        d2 = pt.shuffle_donors(rec.iloc[::-1], f.sample(frac=1, random_state=3), seed=20261015)
        self.assertEqual(d.to_dict(), d2.to_dict())
        with self.assertRaises(ValueError):
            pt.shuffle_donors(f, f.iloc[:5], seed=1)

    def test_same_label_donor(self):
        f = self._frame()
        labs = {s: (["Atelectasis"] if i % 2 else []) for i, s in enumerate(f["study_id"])}
        out = pt.same_label_donor(f.iloc[:20], f, labs, seed=20261015).set_index("study_id")
        g = f.set_index("study_id")
        for sid, r in out.iterrows():
            if isinstance(r["donor_study_id"], str):
                dn = r["donor_study_id"]
                self.assertEqual(list(g.loc[sid, list(LABEL_COLUMNS)]), list(g.loc[dn, list(LABEL_COLUMNS)]))
                self.assertEqual(pt.view_group(g.loc[sid, "view_position"]), pt.view_group(g.loc[dn, "view_position"]))
                self.assertNotEqual(g.loc[sid, "subject_id"], g.loc[dn, "subject_id"])
                self.assertAlmostEqual(r["jaccard"], pt.jaccard(labs[sid], labs[dn]))
            else:
                self.assertEqual(r["n_candidates"], 0)
        out2 = pt.same_label_donor(f.iloc[:20], f.iloc[::-1], labs, seed=20261015).set_index("study_id")
        pd.testing.assert_frame_equal(out, out2.loc[out.index])
        self.assertEqual(pt.view_group("AP AXIAL"), "AP")
        self.assertEqual(pt.jaccard([], []), 1.0)


if __name__ == "__main__":
    unittest.main()
