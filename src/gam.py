"""Single-GPU gradient measurements and training-time GAM experiments."""

import math
import time

import torch


def is_aifi(name):
    return name.removeprefix('module.').startswith('encoder.encoder.')


def objective_gradients(detection, dsi, parameters, scale):
    # A retained graph lets the ordinary full-model backward handle every parameter.
    return tuple(
        tuple(None if grad is None else grad.detach().float() / scale for grad in
              torch.autograd.grad(loss * scale, parameters, retain_graph=True, allow_unused=True))
        for loss in (detection, dsi)
    )


def gradient_geometry(g_det, g_dsi):
    shared = [(det, dsi) for det, dsi in zip(g_det, g_dsi) if det is not None and dsi is not None]
    if not shared:
        return None, None
    summary = torch.stack([
        torch.stack(((det * dsi).sum(), det.square().sum(), dsi.square().sum()))
        for det, dsi in shared
    ]).sum(dim=0)
    dot, det_sq, dsi_sq = summary.tolist()
    if not all(map(math.isfinite, (dot, det_sq, dsi_sq))):
        return None, None
    det_norm, dsi_norm = math.sqrt(det_sq), math.sqrt(dsi_sq)
    norms = (det_norm, dsi_norm)
    if min(norms) <= 1e-12:
        return None, norms
    return max(-1., min(1., (dot / det_norm) / dsi_norm)), norms


def gradvac_coefficient(cosine, target, det_norm, dsi_norm):
    # Keep the component perpendicular to detection and solve for the parallel one.
    perpendicular = math.sqrt(max(0., 1. - cosine**2))
    if cosine >= target or perpendicular <= 1e-6:
        return 0., cosine
    parallel_delta = target * perpendicular / math.sqrt(1. - target**2) - cosine
    parallel_delta = min(1., max(0., parallel_delta))
    parallel = cosine + parallel_delta
    corrected_cosine = parallel / math.hypot(parallel, perpendicular)
    return parallel_delta * dsi_norm / det_norm, corrected_cosine


def predict_sgd_terms(g_det, g_dsi, learning_rates):
    terms = []
    for det, dsi, lr in zip(g_det, g_dsi, learning_rates):
        if det is not None and lr > 0:
            cross = (det * dsi).sum() if dsi is not None else det.new_zeros(())
            terms.append(lr * torch.stack((det.square().sum(), cross)))
    if not terms:
        return 0., 0.
    return tuple(torch.stack(terms).sum(dim=0).tolist())


def predictive_multiplier(previous, gam_weight, det_energy, cross):
    if gam_weight <= 0 or det_energy <= 1e-12 or not all(map(math.isfinite, (det_energy, cross))):
        return previous, 0.
    candidates = (0.5, 0.75, 1., 1.25, 1.5)
    # Normalize the Taylor change by the predicted detection-only descent.
    # Its constant term cancels when comparing the candidates.
    def score(multiplier):
        return (-gam_weight * multiplier * cross / det_energy
                + 0.25 * (multiplier - 1.)**2 + 0.10 * (multiplier - previous)**2)

    available = (m for m in candidates if abs(m - previous) <= 0.25)
    selected = min(available, key=lambda m: (score(m), abs(m - 1.)))
    predicted_delta = -det_energy - gam_weight * selected * cross
    return selected, predicted_delta


class GAMExperiment:
    def __init__(self, cfg):
        self.mode = cfg.get('mode', 'original')
        if self.mode not in {'original', 'A', 'B', 'C', 'D'}:
            raise ValueError(f'Unknown GAM experiment {self.mode!r}')
        self.enabled = self.mode != 'original'
        self.probe_every = int(cfg.get('probe_every', 1 if self.mode in {'B', 'C'} else 20))
        if self.probe_every < 0 or (self.mode != 'A' and self.enabled and self.probe_every == 0):
            raise ValueError('B, C and D require probe_every >= 1. Other modes allow zero.')
        self.state = {}
        self.parameters = ()
        self.probe_count = 0
        self.probe_seconds = 0.
        self.probe_records = []

    def state_dict(self):
        return {'mode': self.mode, 'values': dict(self.state)}

    def load_state_dict(self, state):
        if state['mode'] != self.mode:
            raise ValueError('Resume requires the same GAM mode. Use tuning for a fresh run.')
        self.state = dict(state['values'])

    def start_epoch(self, model, optimizer=None):
        if self.enabled:
            self.parameters = tuple(p for name, p in model.named_parameters()
                                    if p.requires_grad and is_aifi(name))
            if not self.parameters:
                raise ValueError('No trainable AIFI parameters matched encoder.encoder.')
        if self.mode == 'D':
            self.optimizer = optimizer
        self.probe_count = 0
        self.probe_seconds = 0.
        self.probe_records = []

    def losses(self, criterion, outputs, targets, metas, scaler, metrics):
        if not self.enabled:
            return criterion(outputs, targets, **metas), None

        losses, dsi = criterion(outputs, targets, return_raw_distill=True, **metas)
        if dsi is None:
            raise ValueError('GAM experiments require the DSI loss.')
        detection = sum(value for key, value in losses.items() if not key.startswith('loss_distill'))
        weight = criterion.weight_dict['loss_distill']
        correction = None
        effective = weight
        probe = self.probe_every and metas['global_step'] % self.probe_every == 0
        if probe:
            started = time.perf_counter()
            scale = scaler.get_scale() if scaler is not None else 1.
            g_det, g_dsi = objective_gradients(detection, dsi, self.parameters, scale)
            cosine, norms = gradient_geometry(g_det, g_dsi)
            self.probe_count += 1
            record = {'step': metas['global_step'], 'cosine': cosine}
            if norms is not None:
                metrics.update(aifi_det_l2=norms[0], aifi_dsi_l2=norms[1])
                record.update(det_l2=norms[0], dsi_l2=norms[1])
            if cosine is not None:
                metrics.update(aifi_cosine=cosine, aifi_conflict=float(cosine < 0))
                if self.mode == 'B':
                    effective = weight * (1. + 0.5 * cosine)
                    losses['loss_distill'] = torch.nan_to_num(dsi * effective, nan=0.)
                elif self.mode == 'C':
                    prior = self.state.get('aifi_cosine_ema', cosine)
                    target = max(-0.95, min(0.95, prior))
                    coefficient, after = gradvac_coefficient(cosine, target, *norms)
                    self.state['aifi_cosine_ema'] = 0.95 * prior + 0.05 * cosine
                    after = after if weight > 0 else cosine
                    metrics.update(aifi_cosine_after=after, aifi_alignment_target=target,
                                   aifi_surgery=float(coefficient > 0 and weight > 0))
                    record.update(cosine_after=after, target=target)
                    if coefficient > 0 and weight > 0:
                        correction = (weight * coefficient, g_det, g_dsi)
                elif self.mode == 'D':
                    group_by_param = {id(p): group for group in self.optimizer.param_groups
                                      for p in group['params']}
                    learning_rates = [group_by_param[id(p)]['lr'] for p in self.parameters]
                    terms = predict_sgd_terms(g_det, g_dsi, learning_rates)
                    previous = self.state.get('multiplier', 1.)
                    chosen, delta = predictive_multiplier(previous, weight, *terms)
                    self.state['multiplier'] = chosen
                    metrics.update(predicted_det_delta=delta)
                    record.update(multiplier=chosen, predicted_det_delta=delta)
            record['lambda_gam'] = weight
            self.probe_records.append(record)
            self.probe_seconds += time.perf_counter() - started

        det_value = detection.detach().item()
        dsi_value = dsi.detach().item()
        if self.mode == 'D':
            effective = weight * self.state.get('multiplier', 1.)
            if effective != weight:
                losses['loss_distill'] = torch.nan_to_num(dsi * effective, nan=0.)
            if math.isfinite(det_value):
                previous = self.state.get('det_ema', det_value)
                trend = det_value - previous
                self.state['det_ema'] = 0.95 * previous + 0.05 * det_value
                metrics.update(controller_det_trend=trend)
                if probe:
                    record.update(det_loss=det_value, det_trend=trend,
                                  dsi_loss=dsi_value if math.isfinite(dsi_value) else None,
                                  epoch_progress=(metas['step'] + 1) / metas['epoch_step'])
        if probe:
            record['lambda_effective'] = effective
        metrics.update(loss_det=det_value, loss_dsi_raw=dsi_value,
                       gam_lambda=weight, dsi_lambda_effective=effective)
        return losses, correction

    @torch.no_grad()
    def apply_correction(self, correction, scaler):
        if correction is None:
            return
        coefficient, g_det, g_dsi = correction
        scale = scaler.get_scale() if scaler is not None else 1.
        for parameter, det, dsi in zip(self.parameters, g_det, g_dsi):
            if det is not None and dsi is not None:
                parameter.grad.add_(det, alpha=coefficient * scale)
