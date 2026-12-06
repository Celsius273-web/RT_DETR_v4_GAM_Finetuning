"""Run standalone against the patched checkout: python -m unittest test_gam."""
import ast
import importlib.util
import math
import sys
import time
from types import SimpleNamespace
import os
from pathlib import Path
import unittest

import torch

root = Path(os.environ.get('RTDETR_ROOT', 'upstream'))
spec = importlib.util.spec_from_file_location('gam', root / 'engine/solver/gam.py')
gam = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gam)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Module()
        self.encoder.encoder = torch.nn.ParameterList([
            torch.nn.Parameter(torch.tensor([1., 2.])),
            torch.nn.Parameter(torch.tensor(2.)),
            torch.nn.Parameter(torch.tensor(3.)),
        ])
        self.projector = torch.nn.Parameter(torch.tensor(4.))
        self.decoder = torch.nn.Parameter(torch.tensor(5.))

    def objectives(self):
        shared, det_only, dsi_only = self.encoder.encoder
        detection = shared[0] + 2 * det_only + 3 * self.decoder
        dsi = -shared[0] + shared[1] + 4 * dsi_only + 5 * self.projector
        return detection, dsi


class Criterion:
    weight_dict = {'loss_distill': 5.}

    def __call__(self, outputs, targets, return_raw_distill=False, **kwargs):
        det, dsi = outputs
        losses = {'loss_mal': det / 2, 'loss_bbox_aux_0': det / 2,
                  'loss_distill': self.weight_dict['loss_distill'] * dsi,
                  'loss_distill_aux_0': 0. * det}
        return (losses, dsi) if return_raw_distill else losses


class Metrics(dict):
    def update(self, **kwargs):
        super().update(kwargs)


def load_functions(path, names, namespace):
    source = path.read_text()
    tree = ast.parse(source)
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), namespace)


class ToyLogger:
    def __init__(self, **kwargs):
        self.meters = {}
        self.totals = {}
        self.counts = {}

    def add_meter(self, *args):
        pass

    def log_every(self, batches, *args):
        return iter(batches)

    def update(self, **kwargs):
        for key, value in kwargs.items():
            self.totals[key] = self.totals.get(key, 0.) + float(value)
            self.counts[key] = self.counts.get(key, 0) + 1

    def synchronize_between_processes(self):
        self.meters = {key: SimpleNamespace(global_avg=total / self.counts[key])
                       for key, total in self.totals.items()}


class TestGAM(unittest.TestCase):
    def test_a_preserves_gradients_and_reports_raw_dsi(self):
        for mode in ('original', 'A'):
            model = Toy()
            exp = gam.GAMExperiment({'mode': mode, 'probe_every': 1})
            exp.start_epoch(model)
            metrics = Metrics()
            losses, correction = exp.losses(
                Criterion(), model.objectives(), None, {'global_step': 0}, None, metrics)
            sum(losses.values()).backward()
            exp.apply_correction(correction, None)
            shared, det_only, dsi_only = model.encoder.encoder
            torch.testing.assert_close(shared.grad, torch.tensor([-4., 5.]))
            self.assertEqual(det_only.grad.item(), 2.)
            self.assertEqual(dsi_only.grad.item(), 20.)
            self.assertEqual(model.projector.grad.item(), 25.)
            self.assertEqual(model.decoder.grad.item(), 3.)
            if mode == 'A':
                self.assertAlmostEqual(metrics['aifi_cosine'], -(0.5**0.5), places=6)
                self.assertEqual(metrics['loss_dsi_raw'], 33.)
                self.assertEqual(metrics['loss_det'], 20.)

    def test_b_applies_one_weight_to_all_dsi_paths(self):
        model, metrics = Toy(), Metrics()
        exp = gam.GAMExperiment({'mode': 'B'})
        exp.start_epoch(model)
        losses, correction = exp.losses(
            Criterion(), model.objectives(), None, {'global_step': 0}, None, metrics)
        sum(losses.values()).backward()
        exp.apply_correction(correction, None)
        weight = 5 * (1 - 0.5 * 0.5**0.5)
        self.assertAlmostEqual(metrics['dsi_lambda_effective'], weight, places=6)
        torch.testing.assert_close(model.encoder.encoder[0].grad, torch.tensor([1-weight, weight]))
        self.assertAlmostEqual(model.projector.grad.item(), 5 * weight, places=5)
        self.assertEqual(model.decoder.grad.item(), 3.)

    def test_c_corrects_only_shared_dsi_before_scaler_and_clipping(self):
        for use_amp in (False, True):
            model, metrics = Toy(), Metrics()
            exp = gam.GAMExperiment({'mode': 'C'})
            exp.load_state_dict({'mode': 'C', 'values': {'aifi_cosine_ema': 0.}})
            exp.start_epoch(model)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            scaler = torch.amp.GradScaler('cpu', init_scale=128.) if use_amp else None
            losses, correction = exp.losses(
                Criterion(), model.objectives(), None, {'global_step': 0}, scaler, metrics)
            loss = sum(losses.values())
            (scaler.scale(loss) if use_amp else loss).backward()
            exp.apply_correction(correction, scaler)
            if use_amp:
                scaler.unscale_(optimizer)
            shared, det_only, dsi_only = model.encoder.encoder
            torch.testing.assert_close(shared.grad, torch.tensor([1., 5.]))
            self.assertEqual(det_only.grad.item(), 2.)
            self.assertEqual(dsi_only.grad.item(), 20.)
            self.assertEqual(model.projector.grad.item(), 25.)
            self.assertEqual(model.decoder.grad.item(), 3.)
            self.assertAlmostEqual(metrics['aifi_cosine_after'], 0., places=6)
            restored = gam.GAMExperiment({'mode': 'C'})
            restored.load_state_dict(exp.state_dict())
            self.assertEqual(restored.state, exp.state)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            self.assertLessEqual(shared.grad.norm().item(), 0.1)
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            self.assertLess(shared[0].item(), 1.)

    def test_c_limits_correction_and_handles_collinear_gradients(self):
        self.assertEqual(gam.gradvac_coefficient(-1., 0., 1., 2.), (0., -1.))
        coefficient, after = gam.gradvac_coefficient(-0.8, 0.95, 1., 2.)
        self.assertEqual(coefficient, 2.)
        self.assertLess(after, 0.95)

    def test_d_taylor_terms_and_controller_penalties(self):
        terms = gam.predict_sgd_terms(
            (torch.tensor([2., 1.]), torch.tensor([1.])),
            (torch.tensor([-1., 0.]), None), (0.1, 0.2))
        self.assertAlmostEqual(terms[0], 0.7)
        self.assertAlmostEqual(terms[1], -0.2)
        self.assertEqual(gam.predictive_multiplier(1., 5., *terms)[0], 0.75)
        self.assertEqual(gam.predictive_multiplier(0.75, 5., *terms)[0], 0.5)
        self.assertEqual(gam.predictive_multiplier(1., 5., 0.7, 0.2)[0], 1.25)
        self.assertEqual(gam.predictive_multiplier(0.75, 5., 0.7, 0.)[0], 1.)
        self.assertEqual(gam.predictive_multiplier(1., 5., 0., 0.), (1., 0.))

    def test_d_holds_a_bounded_action_and_restores_state(self):
        model, metrics = Toy(), Metrics()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        exp = gam.GAMExperiment({'mode': 'D', 'probe_every': 2})
        exp.start_epoch(model, optimizer)
        for step in range(2):
            losses, _ = exp.losses(Criterion(), model.objectives(), None,
                                   {'global_step': step, 'step': step, 'epoch_step': 2},
                                   None, metrics)
            self.assertEqual(metrics['dsi_lambda_effective'], 3.75)
            self.assertEqual(losses['loss_distill'].item(), 33. * 3.75)
        self.assertEqual(exp.probe_count, 1)
        resumed = gam.GAMExperiment({'mode': 'D'})
        resumed.load_state_dict(exp.state_dict())
        self.assertEqual(resumed.state, exp.state)
        with self.assertRaises(ValueError):
            gam.GAMExperiment({'mode': 'B'}).load_state_dict(exp.state_dict())

    def test_upstream_training_loop_steps_in_all_modes(self):
        # Execute the checked-in training functions with a toy model and no COCO imports.
        ns = dict(torch=torch, math=math, sys=sys, time=time, Iterable=list, is_aifi=gam.is_aifi,
                  GAMExperiment=gam.GAMExperiment, MetricLogger=ToyLogger,
                  SmoothedValue=lambda **kwargs: None,
                  dist_utils=SimpleNamespace(is_main_process=lambda: True, reduce_dict=lambda x: {k: v.detach() for k, v in x.items()}))
        load_functions(root / 'engine/solver/det_engine.py',
                       {'train_one_epoch', '_compute_encoder_transformer_grad_percentage'}, ns)

        class LoopToy(Toy):
            def forward(self, samples, **kwargs):
                return {'pred_boxes': samples, 'objectives': self.objectives()}

        class LoopCriterion(Criterion):
            distill_adaptive_params = {'enabled': True}

            def train(self):
                pass

            def __call__(self, outputs, *args, **kwargs):
                return super().__call__(outputs['objectives'], *args, **kwargs)

        outcomes = {}
        for use_amp in (False, True):
            for mode in ('original', 'A', 'B', 'C', 'D'):
                model = LoopToy()
                exp = gam.GAMExperiment({'mode': mode, 'probe_every': 1})
                if mode == 'C':
                    exp.state['aifi_cosine_ema'] = 0.
                scaler = torch.amp.GradScaler('cpu', init_scale=128.) if use_amp else None
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
                stats, ratios = ns['train_one_epoch'](
                    False, None, model, LoopCriterion(), [(torch.zeros(1), [])] * 2,
                    optimizer, torch.device('cpu'), 0, max_norm=0.1, scaler=scaler, gam=exp)
                self.assertEqual(len(ratios), 2)
                self.assertTrue(all(0 < ratio <= 100 for ratio in ratios))
                if mode != 'original':
                    self.assertEqual(stats['gradient_probe_count'], 2)
                outcomes[mode] = list(p.detach().clone() for p in model.parameters())
            for a, original in zip(outcomes['A'], outcomes['original']):
                torch.testing.assert_close(a, original, rtol=0, atol=0)

    def test_zero_norm_undefined(self):
        self.assertEqual(gam.gradient_geometry((torch.zeros(2),), (torch.ones(2),))[0], None)

    def test_scaled_probe(self):
        model = Toy()
        params = tuple(model.encoder.encoder)
        for scale in (1., 128.):
            det, dsi = gam.objective_gradients(*model.objectives(), params, scale)
            torch.testing.assert_close(det[0], torch.tensor([1., 0.]))
            torch.testing.assert_close(dsi[0], torch.tensor([-1., 1.]))
            self.assertIsNone(det[2])
            self.assertIsNone(dsi[1])
            self.assertTrue(all(p.grad is None for p in params))


if __name__ == '__main__':
    unittest.main()
