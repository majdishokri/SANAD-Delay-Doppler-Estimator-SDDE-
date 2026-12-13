"""Experimental gate-only repair, deliberately separate from frozen C/GC."""
import math
import torch
from terrestrial_corrected import SDDEEstimator, LSChannelEstimator, AUDIT_TRACE, trace_metric

class GuardedReceiver(SDDEEstimator):
    def __init__(self,*args,guard_sigma=25.,guard_fraction=.01,**kwargs):
        super().__init__(*args,**kwargs)
        self.guard_sigma=float(guard_sigma)
        self.guard_fraction=float(guard_fraction)
    def call(self, y, no):
        yp = self._extract_pilots(y)
        ls, var = LSChannelEstimator.estimate_at_pilot_locations(self, yp, no)
        B, R, A = ls.shape[:3]
        z = ls.reshape(B, R, A, self.g, self.p)
        v = torch.broadcast_to(var, ls.shape).reshape_as(z.real)
        idx = self._act.expand(B, R, A, -1, -1)
        raw = z.gather(-1, idx).reshape(B, R, A, self.g, 2, self.m).permute(0, 1, 3, 4, 2, 5)
        nv = v.gather(-1, idx).reshape(B, R, A, self.g, 2, self.m).permute(0, 1, 3, 4, 2, 5)
        # Robust anomaly indicator uses only observed pilots and supplied noise.
        innovation = (raw[...,1:-1] - .5*(raw[...,2:]+raw[...,:-2])).abs().square()
        med = innovation.median(-1,keepdim=True).values / math.log(2.)
        floor = torch.maximum(med,1.5*nv[...,1:-1]).clamp_min(1e-12)
        fraction = (innovation > self.guard_sigma * floor).float().mean((3,4,5))
        flag = fraction >= self.guard_fraction
        self.last_flag = flag.detach()
        h, e = self.core(raw, nv)

        bins = self._bins[None, None, :, :, None, :].expand(B, R, self.g, 2, A, self.m)
        noise_floor = torch.maximum(nv.mean(dim=(3, 4, 5)), 1e-7 * raw.abs().square().mean(dim=(3, 4, 5))).clamp_min(torch.finfo(nv.dtype).tiny)
        ratio = (h.index_select(3, self._epochs).gather(-1, bins) - raw).abs().square().mean(dim=(3, 4, 5)) / noise_floor
        t = ((ratio - self.gate_limit) / self.gate_limit).clamp(0, 1)
        weight = 1 - t.square() * (3 - 2 * t)
        weight = torch.where(torch.isfinite(ratio), weight, 0.)
        # Do not send flagged streams to a fallback shown to hurt under gross corruption.
        # Nonfinite output may still force the original fallback below.
        weight = torch.where(flag, torch.ones_like(weight), weight)

        h = h.index_select(-1, self._eff).permute(0, 1, 4, 2, 3, 5).reshape(B, R, A, self.tx, self.st, self.nt, -1)
        e = e.index_select(-1, self._eff).permute(0, 1, 4, 2, 3, 5).reshape_as(h.real)
        weight = weight.reshape(B, R, 1, self.tx, self.st, 1, 1)
        valid = torch.isfinite(h) & torch.isfinite(e) & (e >= 0)
        if AUDIT_TRACE is not None:
            trace_metric("fallback_gate_fraction", (weight < 1).float())
            trace_metric("invalid_fraction", (~valid).float())
        if getattr(self, "audit_disable_fallback", False):
            return h, e.clamp_min(0) * self.err_var_scale

        if (weight < 1).any() or not valid.all():
            hc, vc = self.compact(y, no)
            weight = torch.where(valid, weight, 0.)
            h = torch.where(valid, h, hc)
            e = torch.where(valid, e, vc)
            out = hc + weight * (h - hc)
            ev = ((1 - weight) * vc.clamp_min(0).sqrt() + weight * (e.clamp_min(0) * self.err_var_scale).sqrt()).square()
            ev = torch.where(weight == 0, vc, ev)
            return torch.where(weight == 0, hc, torch.where(weight == 1, h, out)), ev

        return h, e.clamp_min(0) * self.err_var_scale
