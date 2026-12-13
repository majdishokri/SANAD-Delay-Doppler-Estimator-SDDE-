# SPDX-License-Identifier: Apache-2.0
"""SANAD Delay-Doppler Estimator (SDDE) - Accelerated Drop-In Implementation."""
import math
import torch
from torch import nn


def karcher_spd_mean(covs, *, steps=3, alpha=0.75, eps=1e-6, log_clamp=20.0):
    """Riemannian Karcher/Frechet mean on the CAT(0) SPD manifold P_A via Mann geodesic steps."""
    A = covs.shape[-1]
    eye = torch.eye(A, dtype=covs.dtype, device=covs.device)
    covs_reg = 0.5 * (covs + covs.mH) + eps * eye
    R = covs_reg.mean(dim=-3)
    for _ in range(steps):
        evals, evecs = torch.linalg.eigh(R)
        evals = evals.clamp_min(eps)
        inv_sqrt = evals.rsqrt()
        sqrt_evals = evals * inv_sqrt
        R_inv_sqrt = (evecs * inv_sqrt.unsqueeze(-2)) @ evecs.mH
        R_sqrt = (evecs * sqrt_evals.unsqueeze(-2)) @ evecs.mH
        M = R_inv_sqrt.unsqueeze(-3) @ covs_reg @ R_inv_sqrt.unsqueeze(-3)
        M = 0.5 * (M + M.mH)
        m_evals, m_evecs = torch.linalg.eigh(M)
        m_log = (m_evecs * m_evals.clamp_min(eps).log().unsqueeze(-2)) @ m_evecs.mH
        tangent = alpha * m_log.mean(dim=-3)
        t_evals, t_evecs = torch.linalg.eigh(tangent)
        step_exp = (t_evecs * t_evals.clamp(-log_clamp, log_clamp).exp().unsqueeze(-2)) @ t_evecs.mH
        R = R_sqrt @ step_exp @ R_sqrt
        R = 0.5 * (R + R.mH)
    return R


class RiemannianSpatialFilter(nn.Module):
    """CAT(0) Karcher-mean spatial covariance and Wiener MMSE projection."""
    def __init__(self, steps=3, alpha=0.75, subbands=8, snr_pivot=15.0, log_clamp=20.0):
        super().__init__()
        self.steps = int(steps)
        self.alpha = float(alpha)
        self.subbands = int(subbands)
        self.snr_pivot = float(snr_pivot)
        self.log_clamp = float(log_clamp)

    def estimate_filter(self, y, noise_var, eff_noise_var):
        L_total, A = y.shape[-2], y.shape[-1]
        tiny = torch.finfo(noise_var.dtype).tiny
        K = min(self.subbands, max(1, L_total // max(A, 4)))
        if K < 2 or A == 1:
            eye = torch.eye(A, dtype=y.dtype, device=y.device).expand(*y.shape[:-2], A, A)
            return eye, y.real.new_ones(*y.shape[:-2])
        L = L_total // K
        yk = y[..., :K * L, :].reshape(*y.shape[:-2], K, L, A)
        # Antenna observations are rows h^T, not h^H. Form E[h h^H].
        # The existing residual @ W_s.T applies the physical column filter.
        covs = (yk.transpose(-1, -2) @ yk.conj()) / float(L)
        R_karcher = karcher_spd_mean(covs, steps=self.steps, alpha=self.alpha, eps=1e-6, log_clamp=self.log_clamp)
        lam, U = torch.linalg.eigh(R_karcher)
        lam_sig = (lam - noise_var).clamp_min(0.0)
        w_eigs = lam_sig / (lam_sig + eff_noise_var.clamp_min(tiny))
        sig_pow = y.abs().square().mean(dim=(-2, -1))
        stream_snr = sig_pow / noise_var.squeeze(-1).clamp_min(tiny)
        alpha_r = (1.0 / (1.0 + stream_snr / self.snr_pivot)).unsqueeze(-1)
        w_eff = (1.0 - alpha_r) + alpha_r * w_eigs
        W_s = (U * w_eff.unsqueeze(-2)) @ U.mH
        ret_res = w_eff.square().mean(dim=-1)
        return W_s, ret_res


class DelayDopplerCore(nn.Module):
    """Inputs [B,R,G,2,A,M], output [B,R,G,T,A,N]."""
    def __init__(self, n, bins, cp, times, *, paths=20, oversample=8, margin=12,
                 stop_scale=3., residual_scale=3., ridge=1e-6, refine_steps=3,
                 doppler_limit=.005, spatial_scale=.125, residual_time_shrink=1.5,
                 pool_residual_power=True, adaptive_stop=True, adaptive_var=True,
                 riemannian_residual=True, karcher_steps=3, snr_pivot=15.0, var_floor=0.35,
                 num_rows=4, num_cols=4, dtype=torch.float32, device='cpu'):
        super().__init__()
        if not (isinstance(paths, int) and 1 <= paths <= 24 and oversample in (4, 8, 16)
                and isinstance(margin, int) and margin >= 0 and isinstance(refine_steps, int)
                and 0 <= refine_steps <= 4 and 0 < doppler_limit <= .15 and stop_scale > 0
                and residual_scale >= 0 and ridge > 0 and spatial_scale >= 0
                and residual_time_shrink >= 0 and num_rows >= 1 and num_cols >= 1
                and isinstance(karcher_steps, int) and 1 <= karcher_steps <= 10
                and snr_pivot > 0 and 0.0 <= var_floor <= 1.0
                and all(math.isfinite(x) for x in (stop_scale, residual_scale, ridge, doppler_limit, spatial_scale, residual_time_shrink, snr_pivot, var_floor))):
            raise ValueError('invalid estimator settings')
        bins = torch.as_tensor(bins, dtype=torch.long, device='cpu')
        if bins.ndim != 2 or bins.shape[-1] < 4:
            raise ValueError('expected uniform pilot comb')
        self.n = int(n)
        self.m = int(bins.shape[-1])
        self.paths = paths
        self.os = oversample
        self.rows = int(num_rows)
        self.cols = int(num_cols)
        self.a = self.rows * self.cols
        if adaptive_stop:
            doppler_factor = 1.0 + 0.10 * min(1.0, max(0.0, (float(doppler_limit) - 0.005) / 0.095))
            self.stop = float(stop_scale) * doppler_factor
        else:
            self.stop = float(stop_scale)
        self.residual = float(residual_scale)
        self.ridge = float(ridge)
        self.refine_steps = refine_steps
        self.nu_limit = float(doppler_limit)
        self.spatial = float(spatial_scale)
        self.temporal = float(residual_time_shrink)
        self.pool_residual_power = bool(pool_residual_power)
        self.adaptive_var = bool(adaptive_var)
        self.var_floor = float(var_floor)
        self.riemannian_residual = bool(riemannian_residual)
        self.riemannian_filter = (
            RiemannianSpatialFilter(steps=karcher_steps, alpha=0.75, subbands=8, snr_pivot=snr_pivot)
            if self.riemannian_residual else None
        )
        spacing = bins.diff(dim=-1)
        if not (spacing == spacing[0, 0]).all() or spacing[0, 0] < 1 or self.m * int(spacing[0, 0]) != self.n or paths >= self.m:
            raise ValueError('full periodic uniform comb with fewer paths than tones required')
        self.lo = -margin
        self.hi = min(int(cp) + margin, self.m - margin - 1)
        if self.hi <= 0 or margin >= self.m // 2:
            raise ValueError('ambiguous delay support')
        self.negative = margin * oversample
        n_fft = self.m * oversample
        q = torch.arange(n_fft)
        search = (q <= self.hi * oversample) | (q >= (self.m - margin) * oversample)
        search_idx = torch.nonzero(search, as_tuple=True)[0]
        left_idx = (search_idx - 1) % n_fft
        right_idx = (search_idx + 1) % n_fft

        pilot = torch.arange(self.m, dtype=torch.float64) * int(spacing[0, 0])
        target = torch.arange(self.n, dtype=torch.float64)[None, :] - bins[:, 0, None]
        lags = torch.arange(self.lo, self.hi + 1, dtype=torch.float64)
        F = torch.exp((-2j * math.pi / self.n) * pilot[:, None] * lags[None, :])
        J = F.mH / self.m
        Fb = torch.exp((-2j * math.pi / self.n) * target[:, :, None] * lags[None, None, :])
        time = torch.as_tensor(times, dtype=torch.float64, device='cpu')
        if time.ndim != 1:
            raise ValueError('time axis must be one-dimensional')
        epoch = torch.tensor([-.5, .5], dtype=torch.float64)
        nu = torch.linspace(-doppler_limit, doppler_limit, 5, dtype=torch.float64)
        mix = torch.exp(-2j * math.pi * nu[:, None] * epoch[None, :]) / 2

        pf = (-2j * math.pi / self.n) * pilot.repeat(2)[:, None]
        pt = (2j * math.pi) * epoch.repeat_interleave(self.m)[:, None]
        ridge_eye = (self.ridge * 2 * self.m) * torch.eye(paths, dtype=torch.complex128)
        gn_damping = 1e-3 * torch.eye(2 * paths, dtype=torch.float64)

        cd = torch.complex128 if dtype == torch.float64 else torch.complex64

        def buf(name, x):
            self.register_buffer(
                name,
                x.to(device=device, dtype=cd if x.is_complex() else dtype if x.is_floating_point() else x.dtype),
                persistent=False,
            )

        for name, x in [
            ('search', search), ('search_idx', search_idx),
            ('left_idx', left_idx), ('right_idx', right_idx),
            ('pilot', pilot), ('target', target), ('time', time),
            ('epoch', epoch), ('mix', mix), ('J', J), ('Fb', Fb),
            ('ridge_eye', ridge_eye), ('gn_damping', gn_damping),
            ('pf', pf), ('pt', pt),
            ('row', torch.arange(self.rows, dtype=torch.float64)),
            ('col', torch.arange(self.cols, dtype=torch.float64)),
        ]:
            buf(name, x)

    def _atoms(self, tau, nu, mask=None):
        f = torch.exp((-2j * math.pi / self.n) * self.pilot[:, None] * tau[..., None, :])
        t = torch.exp(2j * math.pi * self.epoch[:, None] * nu[..., None, :])
        atoms = (t[..., :, None, :] * f[..., None, :, :]).flatten(-3, -2)
        return atoms if mask is None else atoms * mask[..., None, :]

    def _spatial(self, coef, noise):
        if self.spatial == 0 or self.a == 1:
            return coef, coef.real.new_ones(*coef.shape[:-1])
        c = coef.reshape(*coef.shape[:-1], self.rows, self.cols)
        tiny = torch.finfo(coef.real.dtype).tiny
        dr = torch.angle((c[..., 1:, :] * c[..., :-1, :].conj()).sum((-2, -1))) if self.rows > 1 else torch.zeros_like(c[..., 0, 0].real)
        dc = torch.angle((c[..., :, 1:] * c[..., :, :-1].conj()).sum((-2, -1))) if self.cols > 1 else torch.zeros_like(dr)
        for _ in range(2):
            if self.rows > 1:
                c_r = (c * torch.exp(-1j * dc[..., None, None] * self.col[None, :])).sum(-1)
                dr = torch.angle((c_r[..., 1:] * c_r[..., :-1].conj()).sum(-1))
            if self.cols > 1:
                c_c = (c * torch.exp(-1j * dr[..., None, None] * self.row[:, None])).sum(-2)
                dc = torch.angle((c_c[..., 1:] * c_c[..., :-1].conj()).sum(-1))
        u = torch.exp(1j * (dr[..., None, None] * self.row[:, None] + dc[..., None, None] * self.col[None, :])).flatten(-2) / math.sqrt(self.a)
        p = u * (u.conj() * coef).sum(-1, keepdim=True)
        d = coef - p
        innovation = d.abs().square().mean(-1, keepdim=True)
        g = (1 - self.spatial * noise.mean(-1, keepdim=True) * (1 - 1 / self.a) / innovation.clamp_min(tiny)).clamp(0, 1)
        ret = (1.0 / self.a) + (1.0 - 1.0 / self.a) * g.squeeze(-1).square()
        return p + g * d, ret

    def forward(self, z, v):
        B, R, G, K, A, M = z.shape
        if K != 2 or A != self.a or M != self.m:
            raise ValueError('unexpected pilot geometry')
        y = z.permute(0, 1, 2, 3, 5, 4).reshape(B, R, G, 2 * M, A)
        nv = v.mean(dim=(3, 5))
        floor = nv.mean(-1) / (2 * M)
        eps = torch.finfo(v.dtype).eps
        tiny = torch.finfo(v.dtype).tiny
        os_sq = float(self.os ** 2)
        n_fft = M * self.os
        q_valid = int(self.search_idx.numel())
        norm_thresh = math.sqrt(2 * M) * 1e-3
        n_lead = B * R * G
        scale_pilot = -2.0 * math.pi / self.n

        res = y.clone()
        basis = y.new_zeros(B, R, G, 2 * M, self.paths)
        delays, dopplers, alive = [], [], []
        initial_peak = None

        for step in range(self.paths):
            r = res.view(B, R, G, 2, M, A)
            r_ifft = torch.fft.ifft(r, n=n_fft, dim=-2)
            # Support-restricted Doppler beamforming via dense GEMM
            r_val = r_ifft.index_select(-2, self.search_idx)
            comb_val = torch.matmul(self.mix, r_val.reshape(n_lead, 2, q_valid * A)).view(B, R, G, 5, q_valid, A)
            power = (comb_val.real.square() + comb_val.imag.square()).mean(-1) * os_sq
            flat = power.flatten(-2)
            ix = flat.argmax(-1)
            di = ix // q_valid
            qi = ix % q_valid
            fi = self.search_idx[qi]
            pk = flat.gather(-1, ix[..., None]).squeeze(-1)

            # Evaluate parabolic neighbors ONLY at winning (di, fi)
            li = self.left_idx[qi]
            ri = self.right_idx[qi]
            mix_d = self.mix[di]
            r_left = r_ifft.gather(-2, li[..., None, None, None].expand(B, R, G, 2, 1, A)).squeeze(-2)
            r_right = r_ifft.gather(-2, ri[..., None, None, None].expand(B, R, G, 2, 1, A)).squeeze(-2)
            c_left = (mix_d[..., None] * r_left).sum(-2)
            c_right = (mix_d[..., None] * r_right).sum(-2)
            left = (c_left.real.square() + c_left.imag.square()).mean(-1) * os_sq
            right = (c_right.real.square() + c_right.imag.square()).mean(-1) * os_sq

            l = left.clamp_min(tiny).log()
            c = pk.clamp_min(tiny).log()
            rr = right.clamp_min(tiny).log()
            den = l - 2 * c + rr
            delta = torch.where((left > 0) & (right > 0) & (den < -eps), (.5 * (l - rr) / den.clamp_max(-eps)).clamp(-.5, .5), 0.)
            tau = (fi.to(v.dtype) + delta) / self.os
            tau = torch.where(fi >= n_fft - self.negative, tau - M, tau).clamp(self.lo, self.hi)

            # Reuse frequency steering vector f for Doppler extraction and atom construction
            phase_f = (scale_pilot * self.pilot) * tau[..., None]
            f = torch.polar(torch.ones_like(phase_f), phase_f)
            epoch_coef = (f.conj()[..., None, None, :] @ r).squeeze(-2) / float(M)
            nu = (torch.angle((epoch_coef[..., 1, :] * epoch_coef[..., 0, :].conj()).sum(-1)) / (2 * math.pi)).clamp(-self.nu_limit, self.nu_limit)
            if initial_peak is None:
                initial_peak = pk.clamp_min(0)
            phase_t = (2.0 * math.pi * self.epoch) * nu[..., None]
            t_vec = torch.polar(torch.ones_like(phase_t), phase_t)
            q = (t_vec[..., :, None] * f[..., None, :]).flatten(-2)

            if step > 0:
                b_view = basis[..., :step]
                q = q - (b_view @ (b_view.mH @ q.unsqueeze(-1))).squeeze(-1)
                q = q - (b_view @ (b_view.mH @ q.unsqueeze(-1))).squeeze(-1)
            norm = (q.real.square() + q.imag.square()).sum(-1).sqrt()
            active = (pk > torch.maximum(self.stop * floor, 1e-7 * initial_peak)) & (norm > norm_thresh) & torch.isfinite(pk)
            q = q / norm.clamp_min(eps)[..., None] * active[..., None]
            if step < self.paths - 1:
                proj = q.conj().unsqueeze(-2) @ res
                res.sub_(q.unsqueeze(-1) @ proj)
                basis[..., step] = q
            delays.append(tau)
            dopplers.append(nu)
            alive.append(active)

        tau = torch.stack(delays, -1)
        nu = torch.stack(dopplers, -1)
        mask = torch.stack(alive, -1)
        D = self._atoms(tau, nu, mask)

        def fit(d):
            L, info = torch.linalg.cholesky_ex(d.mH @ d + self.ridge_eye, check_errors=False)
            inv = torch.cholesky_solve(d.mH, L)
            inv = torch.where((info == 0)[..., None, None] & torch.isfinite(inv), inv, 0.)
            c = inv @ y
            return inv, c, y - d @ c

        inv, coef, res = fit(D)
        res_energy = res.abs().square().sum((-2, -1))

        nv_sum = nv.sum(-1, keepdim=True)
        for _ in range(self.refine_steps):
            deriv = torch.cat((self.pf * D, self.pt * D), -1)
            jac = deriv - D @ (inv @ deriv)
            gc = coef.conj() @ coef.transpose(-1, -2)
            gram_c = gc.tile(2, 2)
            H = ((jac.mH @ jac) * gram_c).real
            j_res = jac.mH @ res
            rhs = torch.cat((
                (coef.conj() * j_res[..., :self.paths, :]).sum(-1).real,
                (coef.conj() * j_res[..., self.paths:, :]).sum(-1).real,
            ), -1)
            c_diag = inv.abs().square().sum(-1)
            path_noise = (c_diag * nv_sum).clamp_min(tiny)
            path_snr = coef.abs().square().sum(-1) / path_noise
            visc = (0.25 / (1.0 + path_snr)).tile(2)
            scale = H.diagonal(dim1=-2, dim2=-1).clamp_min(eps).sqrt()
            Hs = H / scale[..., None] / scale[..., None, :]
            damping = self.gn_damping + torch.diag_embed(visc)
            step_gn, info = torch.linalg.solve_ex(Hs + damping, (rhs / scale).unsqueeze(-1), check_errors=False)
            step_gn = step_gn.squeeze(-1) / scale
            step_gn = torch.where((info == 0)[..., None] & torch.isfinite(step_gn), step_gn, 0.)
            a, b = step_gn.split(self.paths, -1)
            da = a.clamp(-.35, .35) * mask
            db = b.clamp(-.04, .04) * mask

            tau2 = (tau + da).clamp(self.lo, self.hi)
            nu2 = (nu + db).clamp(-self.nu_limit, self.nu_limit)
            D2 = self._atoms(tau2, nu2, mask)
            iv, c, r = fit(D2)
            r_energy = r.abs().square().sum((-2, -1))
            accept = r_energy < res_energy

            # CUDA: avoid a host synchronization; accepted streams retain full steps.
            if y.is_cuda or not accept.all():
                tau_h = (tau + 0.5 * da).clamp(self.lo, self.hi)
                nu_h = (nu + 0.5 * db).clamp(-self.nu_limit, self.nu_limit)
                D_h = self._atoms(tau_h, nu_h, mask)
                iv_h, c_h, r_h = fit(D_h)
                r_energy_h = r_h.abs().square().sum((-2, -1))
                accept_h = (~accept) & (r_energy_h < res_energy)
                accept = accept | accept_h
                tau2 = torch.where(accept_h[..., None], tau_h, tau2)
                nu2 = torch.where(accept_h[..., None], nu_h, nu2)
                D2 = torch.where(accept_h[..., None, None], D_h, D2)
                iv = torch.where(accept_h[..., None, None], iv_h, iv)
                c = torch.where(accept_h[..., None, None], c_h, c)
                r = torch.where(accept_h[..., None, None], r_h, r)
                r_energy = torch.where(accept_h, r_energy_h, r_energy)

            res_energy = torch.where(accept, r_energy, res_energy)
            tau = torch.where(accept[..., None], tau2, tau)
            nu = torch.where(accept[..., None], nu2, nu)
            D = torch.where(accept[..., None, None], D2, D)
            inv = torch.where(accept[..., None, None], iv, inv)
            coef = torch.where(accept[..., None, None], c, coef)
            res = torch.where(accept[..., None, None], r, res)

        if getattr(self, "record_paths", False):
            self.last_paths = (tau.detach().clone(), nu.detach().clone(), mask.detach().clone())
        C = inv @ inv.mH
        coef_noise = C.diagonal(dim1=-2, dim2=-1).real[..., None] * nv[..., None, :]
        cs, ret = self._spatial(coef, coef_noise)

        F = torch.exp((-2j * math.pi / self.n) * self.target[None, None, :, :, None] * tau[..., None, :])
        T = torch.exp(2j * math.pi * self.time[:, None] * nu[..., None, :])
        full = T[..., :, None, :] * F[..., None, :, :]
        if torch.is_grad_enabled():
            full = full * mask[..., None, None, :]
        else:
            full.mul_(mask[..., None, None, :])

        r = res.reshape(B, R, G, 2, M, A)
        d = D.reshape(B, R, G, 2, M, self.paths)
        iv = inv.reshape(B, R, G, self.paths, 2, M).transpose(-3, -2)
        # Keep separate GEMMs to preserve accumulation order.
        tap = self.J @ r
        U = self.J @ d
        cross = iv @ self.J.mH
        residual_tap_norm = (1 / M + (U @ C.unsqueeze(-3) * U.conj()).sum(-1).real - 2 * (U * cross.transpose(-1, -2)).sum(-1).real).clamp_min(0)
        tapvar = residual_tap_norm[..., None] * nv[..., None, None, :]
        power = tap.abs().square().mean(-1)
        nf = tapvar.mean(-1)
        if self.pool_residual_power:
            power = power.mean(dim=-2, keepdim=True)
            nf_for_gain = nf.mean(dim=-2, keepdim=True)
        else:
            nf_for_gain = nf
        gain = (1 - self.residual * nf_for_gain / power.clamp_min(tiny)).clamp(0, 1)
        gain = torch.where(nf == 0, 1., gain)
        Fb = self.Fb[None, None, :, None, :, :]
        residual = Fb @ (tap * gain[..., None])
        if self.riemannian_filter is not None and self.a > 1 and self.spatial > 0:
            nv_mean = nv.mean(-1, keepdim=True)
            W_s, ret_res = self.riemannian_filter.estimate_filter(y, nv_mean, nv_mean / M)
            # Contiguous batched GEMM (replaces slow 7D broadcast einsum)
            residual = residual @ W_s.transpose(-1, -2).unsqueeze(-3)
        else:
            ret_res = y.real.new_ones(B, R, G)
        diff = (residual[..., 1, :, :] - residual[..., 0, :, :]) * .5
        dp = diff.abs().square().mean((-2, -1))
        gain_sq = gain.square()
        dn = (gain_sq * nf).sum(-1).mean(-1) * .5 * ret_res
        tg = (1 - self.temporal * dn / dp.clamp_min(tiny)).clamp(0, 1)
        w1 = .5 + self.time.clamp(-.5, .5) * tg[..., None]
        w0 = 1 - w1
        h = full @ cs.unsqueeze(-3) + w0[..., None, None] * residual[..., 0:1, :, :] + w1[..., None, None] * residual[..., 1:2, :, :]

        if self.adaptive_var:
            path_energy = coef.abs().square().sum(-1) * mask
            total_path_energy = path_energy.sum(-1)
            mean_ret = (ret * path_energy).sum(-1) / total_path_energy.clamp_min(tiny)
            mean_ret = torch.where(total_path_energy > 0, mean_ret, 1.0 / max(1, self.a)).clamp_min(self.var_floor)
            ret_scale = mean_ret[..., None, None]
            ret_sqrt = ret_scale.sqrt()
        else:
            ret_scale = 1.0
            ret_sqrt = 1.0

        Jd = Fb @ (gain[..., None] * U)
        V = (cross * gain[..., None, :]) @ Fb.mH
        if torch.is_grad_enabled():
            eff = full - w0[..., None, None] * Jd[..., 0:1, :, :] - w1[..., None, None] * Jd[..., 1:2, :, :]
        else:
            eff = full
            eff.sub_(w0[..., None, None] * Jd[..., 0:1, :, :])
            eff.sub_(w1[..., None, None] * Jd[..., 1:2, :, :])
        ac = (eff @ C.unsqueeze(-3) * eff.conj()).sum(-1).real * ret_scale
        direct = gain_sq.sum(-1) / M
        ret_res_var = ret_res.clamp_min(self.var_floor)
        rv = (w0.square() * direct[..., 0, None] + w1.square() * direct[..., 1, None]) * ret_res_var[..., None]
        crossfull = w0[..., None, None] * V[..., 0:1, :, :].transpose(-1, -2) + w1[..., None, None] * V[..., 1:2, :, :].transpose(-1, -2)
        varnorm = (ac + rv[..., None] + 2 * ret_sqrt * ret_res_var.sqrt()[..., None, None] * (eff * crossfull).sum(-1).real).clamp_min(0)
        var = varnorm[..., None] * nv[..., None, None, :]
        return h.transpose(-1, -2), var.transpose(-1, -2).clamp_min(0)