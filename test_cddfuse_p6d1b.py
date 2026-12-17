"""P6-D1-B loss, pullback and E4 tests. No optimizer steps."""

import unittest
import torch
import run_cddfuse_p6d1b as r


class TestDirection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r.guard.configure()
        cls.dev = r.d.cuda_device("cuda")
        cls.args, cls.pairs, cls.m, cls.spec, cls.ev = r.protocol(cls.dev)
        cls.loss = r.d.FP32Losses().to(cls.dev)

    def test_splits(self):
        self.assertEqual(len(self.pairs), 1024)
        self.assertEqual(
            len(set(self.ev["cohorts"]["dev"] + self.ev["cohorts"]["confirm"])), 128
        )
        self.assertEqual(
            self.ev["cohorts"]["dev"],
            r.p.read(r.OUT.parent / "cddfuse_p6d1a_v1/fc921ff84a23/plan.json")["ids"],
        )

    def test_direction(self):
        torch.manual_seed(42)
        o, s, y = torch.rand(3, 1, 1, 32, 32, device=self.dev)
        s[:, :, :5] = 0
        m = (s > 0).float()
        y.requires_grad_()
        t = r.targets.targets(o, s, self.loss.sobel)
        vectors = {}
        for arm in r.ARMS:
            value, stats, grads = r.components(arm, o, s, y, m, self.loss)
            self.assertFalse(stats["scale"].requires_grad)
            if arm in ("B0", "B1"):
                orig = r.targets.fusion_loss(r.DESIGN[arm][0], y, t, self.loss.sobel)[0]
                torch.testing.assert_close(value, orig)
                torch.testing.assert_close(
                    torch.autograd.grad(value, y, retain_graph=True)[0],
                    torch.autograd.grad(orig, y)[0],
                )
            vector = torch.autograd.grad(value - stats["intensity"], y)[0]
            src, ref = r.DESIGN[arm]
            torch.testing.assert_close(vector.norm(), grads[ref].norm())
            torch.testing.assert_close(
                vector / vector.norm(), grads[src] / grads[src].norm()
            )
            vectors[arm] = vector
        self.assertFalse(torch.allclose(vectors["B0"], vectors["B1"]))

    def test_blank(self):
        x = torch.zeros(1, 1, 16, 16, device=self.dev)
        for arm in r.ARMS:
            _, stats, _ = r.components(
                arm, x, x, x.clone().requires_grad_(), x, self.loss
            )
            self.assertEqual(float(stats["scale"]), 1.0)
            self.assertEqual(float(stats["match_error"]), 0.0)

    def test_e4_gradients(self):
        parent = r.d.phase1_state()
        models, opts, sched = r.setup(self.dev, self.args, parent, torch.Generator())
        self.assertEqual(sched["encoder"].last_epoch, 4)
        self.assertEqual(
            {int(t["step"]) for t in opts["decoder"].state.values()}, {4000}
        )
        o, s = r.d.source_pair(r.p.image_pair(self.m, "4666"), self.dev)[-1]
        for arm in r.ARMS:
            for model in models.values():
                model.zero_grad(set_to_none=True)
            value, stats = r.forward(
                models, arm, o, s, (s > 0).float(), self.loss, True
            )
            r.guard.check_tensor_list(stats, arm)
            (value / 8).backward()
            r.guard.gradients(models, r.KEYS)
            norms = r.guard.clip_checked(models, r.KEYS, self.args.clip_grad)
            print(
                arm,
                float(stats["scale"]),
                float(stats["structure_norm"]),
                float(stats["match_error"]),
                norms,
            )
        for k, key in r.KEYS.items():
            torch.testing.assert_close(
                models[k].state_dict(), parent[key], check_device=False, rtol=0, atol=0
            )

    def test_interaction(self):
        from unittest.mock import patch
        from pathlib import Path

        ids = ["1", "2", "3", "4"]
        ev = {"strata": dict(zip(ids, ["HH", "HL", "LH", "LL"]))}
        records = {}
        for j, k in enumerate(r.ARMS):
            for i in ids:
                records[k, i] = dict(
                    layout={},
                    scores=[float(j)] * 14,
                    extra=dict(
                        sar_private_S_projection=0.7,
                        sar_private_S_alignment=0.8,
                        sar_private_S_overshoot=0.1,
                        SSIM_O=0.5,
                    ),
                    trials=[dict(kind="grain")],
                )
        with patch.object(r.a, "table") as out, patch.object(
            r.d, "summarize", return_value={}
        ), patch.object(r.p, "rows"), patch.object(r.p, "write"):
            r.summarize(Path("."), ids, records, ev)
            rows = out.call_args.args[1]
            self.assertEqual(len(rows), 18 * 5 * 7)
            for row in rows:
                if row["contrast"] == "interaction":
                    self.assertEqual(
                        row["delta"], -4 if row["metric"] in r.d.METRICS else 0
                    )
