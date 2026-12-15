"""Shared covariance factorization and adaptive subspace algorithm for (iv) and (v).

Use the same measured first and second moments and the same ridge losses
as the joint estimator, in each network's observable input coordinates.
The inner PSD problem on the current span is solved by ADMM. The outer
algorithm tests the fitted factors and full-space curvature before stopping.
"""

from copy import copy
from functools import partial
from time import monotonic

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve_triangular
from scipy.optimize import minimize, nnls
from scipy.sparse.linalg import LinearOperator, eigsh

from moment_coordinates import symmetric_pairs


def _smallest_directions(operator, k, *, v0, tol, maxiter=1800):
    """Use a full symmetric solve for small, nearly degenerate curvature spectra."""
    size = operator.shape[0]
    if size <= 64:
        # Repeated zero eigenvalues in the conservation null space can stall
        # restarted Lanczos. Apply the same operator to each coordinate vector.
        matrix = np.column_stack([operator @ e for e in np.eye(size)])
        values, vectors = eigh((matrix + matrix.T) * 0.5)
        return values[:k], vectors[:, :k]
    return eigsh(operator, k=k, which="SA", v0=v0, tol=tol, maxiter=maxiter)


class DeviceObservations:
    """Optional PyTorch evaluation of batched residuals on CPU or Apple MPS."""

    def __init__(self, f, y, device):
        # Keep NumPy-only fits independent of PyTorch.
        import torch

        if device == "cpu":
            torch.set_num_threads(1)
        self.device = device
        self._as_tensor = partial(torch.as_tensor, dtype=torch.float32, device=device)
        self.f = self.tensor(f)
        self.y = self.tensor(y)

    def tensor(self, x):
        return self._as_tensor(np.ascontiguousarray(x))

    def loss_gradient(self, matrices):
        k = self.tensor(matrices)
        chunk = 1024 if self.device == "cpu" else min(len(self.f), max(1024, 900000 // len(k)))
        total = 0.
        grad = np.zeros_like(matrices)
        for start in range(0, len(self.f), chunk):
            span = slice(start, start + chunk)
            value, gradient = self._observation_block(k, self.f[span], self.y[span])
            total += value
            grad += gradient
        return total, grad

    @staticmethod
    def _observation_block(k, features, y):
        t = len(features)
        r, n, f = k.shape
        actions = (features @ k.reshape(-1, f).T).reshape(t, r, n)
        mean = actions[:, 0, :]
        error, summed = mean - y, mean + y
        # Difference of the two rank-one moments in numerically stable form.
        er = actions @ error[:, :, None]
        sr = actions @ summed[:, :, None]
        response = (er * summed[:, None, :] + sr * error[:, None, :]) * .5
        ee = (error * error).sum(1)
        loss = ee + .5 * (ee * (summed * summed).sum(1) + (error * summed).sum(1).square())
        if r > 1:
            cov = actions[:, 1:, :]
            cross = actions @ cov.transpose(1, 2)
            response = response + cross @ cov
            loss = loss + cross[:, 1:, :].square().sum((1, 2)) + 2 * (er[:, 1:, 0] * sr[:, 1:, 0]).sum(1)
        g = 4 * (response.reshape(t, -1).T @ features).reshape(r, n, f)
        g[0] = g[0] + 2 * error.T @ features
        return np.sum(loss.cpu().numpy(), dtype=np.float64), g.cpu().numpy().astype(float)

    def penalty(self, matrices):
        k = self.tensor(matrices)
        r, n, f = k.shape
        b = k.reshape(r * n, f)
        pair = (b @ b.T).reshape(r, n, r, n).permute(2, 1, 0, 3).reshape(r * n, r * n)
        vec = k.reshape(r, -1)
        tmp = ((vec @ vec.T) @ vec).reshape(r, n, f) + (pair @ b).reshape(r, n, f)
        value = (k * tmp).flatten(1).sum(1).cpu().numpy().sum(dtype=np.float64) / 2
        return value, (2 * tmp).cpu().numpy().astype(float)

    def mean_function(self, deviations):
        r, n, f = deviations.shape
        if r:
            cov = (self.f @ self.tensor(deviations).reshape(r * n, f).T).reshape(len(self.f), r, n)

        def evaluate(m):
            a = self.f @ self.tensor(m).T
            e, s = a - self.y, a + self.y
            ee = (e * e).sum(1)
            loss = ee + .5 * (ee * (s * s).sum(1) + (e * s).sum(1).square())
            term = .5 * ((e * a).sum(1)[:, None] * s + (s * a).sum(1)[:, None] * e)
            if r:
                ec, sc = cov @ e[:, :, None], cov @ s[:, :, None]
                loss = loss + 2 * (ec * sc).sum((1, 2))
                term = term + .5 * ((ec + sc).transpose(1, 2) @ cov)[:, 0, :]
            g = (2 * e + 4 * term).T @ self.f
            return np.sum(loss.cpu().numpy(), dtype=np.float64), g.cpu().numpy().astype(float)

        return evaluate


class CovarianceSubspaceFit:
    """Joint fits without topology, with optional weighted column conservation.

    The first matrix in k is the observable mean. The remaining matrices
    factor the covariance. The adaptive subspace starts with rank zero and
    grows using directions of negative curvature in the full problem.
    """

    def __init__(self, net, basis, mean_weight, f, y, ridge, conserve, device=None):
        f, y = np.asarray(f, dtype=np.float64), np.asarray(y, dtype=np.float64)
        self.n, self.m = net.n, len(net.source)
        self.basis, self.mean_weight = basis, mean_weight
        self.nf = basis.shape[1]
        self.columns = np.asarray(net.columns, dtype=int)
        # For each internal column j, w[:, j] @ A[:, j] == 1.
        self.weights = net.units[:, None] / net.totals[None, :]
        self.weight_norm2 = np.sum(self.weights**2, axis=0)
        self.small = net.small_problem
        self.compact = self.small and self.n * self.nf <= 64
        self.blocked = not net.use_dense
        if (f.ndim != 2 or not len(f) or f.shape[1] != self.nf
                or y.shape != (len(f), self.n)
                or basis.shape[0] != self.n + self.m or mean_weight.shape != (self.nf,)
                or not np.isfinite(f).all() or not np.isfinite(y).all()):
            raise ValueError("Expected a finite, nonempty normalized regression on this network.")

        self.f, self.y, self.ridge = f, y, ridge
        self.conserve = bool(conserve and len(self.columns))
        self.device=device
        self.yy = np.sum(np.sum(y*y,axis=1)**2)
        feature_gram = f.T @ f
        self.gram = feature_gram + ridge * np.diag(self.mean_weight)
        self.rhs=y.T@f
        physical_gram=self.basis@self.gram@self.basis.T
        self.colscale=np.sqrt(physical_gram.diagonal())
        # The tiny term is only used to generate the first feasible iterate.
        L=np.linalg.cholesky(physical_gram+1e-10*np.eye(self.n+self.m))
        targets=solve_triangular(L,(self.rhs@self.basis.T).T,lower=True).T
        m=np.stack([nnls(L.T,yrow)[0] for yrow in targets])
        if self.conserve:
            m[:, self.columns]=self.project_columns(m[:, self.columns])
        self.initial=m*self.colscale
        metric=physical_gram+.02*np.eye(self.n+self.m)
        self.metric_scales=np.sqrt(metric.diagonal())
        self.metric=metric/self.metric_scales[:,None]/self.metric_scales
        self.metric_factor=np.linalg.cholesky(self.metric)
        np.testing.assert_allclose(self.metric_factor@self.metric_factor.T,self.metric,
                                   rtol=1e-11,atol=1e-12)
        self.eq_dual=np.zeros(len(self.columns))
        # This invertible change of coordinates conditions the factor search.
        # All losses, penalties and convergence checks still use the physical model.
        v,q=eigh(feature_gram+0.05*np.eye(self.nf))
        self.whiten=(q/np.sqrt(v))@q.T
        self.unwhiten=(q*np.sqrt(v))@q.T
        self.width=self.n*(self.n+self.m)
        self.units = np.r_[np.ones(self.n), np.full(self.nf - self.n, 5. if self.small else 10.)]

    def tangent(self, values):
        """Orthogonal projection of covariance directions onto C L = 0."""
        if not self.conserve:
            return values
        out = values.copy()
        part = values[..., self.columns]
        mass = np.sum(self.weights * part, axis=-2, keepdims=True)
        out[..., self.columns] = part - self.weights * (mass / self.weight_norm2)
        return out

    def project_columns(self, values):
        """Project each column onto x >= 0, w.T @ x = 1."""
        w = self.weights
        order = np.argsort(-values / w, axis=0)
        weights = np.take_along_axis(w, order, axis=0)
        sorted_values = np.take_along_axis(values, order, axis=0)
        levels = (np.cumsum(weights * sorted_values, axis=0) - 1.) / np.cumsum(weights**2, axis=0)
        return np.maximum(0., values - w * levels.max(axis=0))

    def mean_gradient(self, gradient, p, physical):
        """Pull the observable gradient back through the weighted normalization."""
        gm = (gradient @ self.basis.T) / self.colscale
        if self.conserve:
            idx = self.columns
            gp = gradient[:, idx]
            mass = np.sum(self.weights * p[:, idx], axis=0)
            gm[:, idx] = (gp - self.weights * np.sum(physical[:, idx] * gp, axis=0)) / mass
        return gm

    def mean_function(self, deviations):
        """Mean step with fixed covariance factors on the selected backend."""
        if self.device is not None:
            return self.device.mean_function(deviations)
        r = len(deviations)
        acts = self.f @ deviations.reshape(r * self.n, self.nf).T
        acts = acts.reshape(len(self.f), r, self.n)

        def evaluate(mean):
            # Difference of two rank-one moments, omitting terms constant in mean.
            a = self.f @ mean.T
            e, s = a - self.y, a + self.y
            ee = np.sum(e * e, axis=1)
            loss = ee + .5 * (ee * np.sum(s * s, axis=1) + np.sum(e * s, axis=1)**2)
            term = .5 * (np.sum(e * a, axis=1)[:, None] * s
                         + np.sum(s * a, axis=1)[:, None] * e)
            if r:
                ec, sc = acts @ e[..., None], acts @ s[..., None]
                loss += 2. * (ec * sc).sum(axis=(1, 2))
                term += .5 * ((ec + sc).transpose(0, 2, 1) @ acts)[:, 0]
            return loss.sum(), (2. * e + 4. * term).T @ self.f

        return evaluate



    def decode(self,x):
        p=x[:self.width].reshape(self.n,self.n+self.m)
        m=p/self.colscale
        if self.conserve:
            a = p[:, self.columns]
            mass = np.sum(self.weights * a, axis=0)
            if np.any(mass <= 0.) or not np.isfinite(mass).all():
                raise ArithmeticError("Conserved columns must have finite positive mass.")
            m[:, self.columns] = a / mass
        D=x[self.width:].reshape(-1,self.n,self.nf)
        k=np.concatenate(((m@self.basis)[None],self.tangent(D@self.whiten)))
        return p,m,k

    def loss(self,x):
        p,m,k=self.decode(x)
        f=self.f
        physical_mean=k[0]
        if self.device is None:
            g=np.zeros_like(k)
            value=self.yy
            r=len(k)
            for pos in range(0,len(f),512):
                block=f[pos:pos+512]
                obs=self.y[pos:pos+len(block)]
                act=(block@k.reshape(r*self.n,self.nf).T).reshape(len(block),r,self.n)
                dots=act@act.transpose(0,2,1)
                target=act@obs[:,:,None]
                err=act[:,0]-obs
                value+=np.sum(err**2)+np.sum(dots**2)-2*np.sum(target**2)
                diff=dots@act-target*obs[:,None]
                g+=4*(diff.reshape(len(block),-1).T@block).reshape(r,self.n,self.nf)
                g[0]+=2*err.T@block
            inner=k.reshape(len(k),-1)@k.reshape(len(k),-1).T
            reg=0.
            for j,mat in enumerate(k):
                term=np.einsum("b,bnf->nf",inner[j],k) + ((k@mat.T)@k).sum(axis=0)
                reg+=np.sum(mat*term)/2
                g[j]+=2*self.ridge*term
        else:
            value,g=self.device.loss_gradient(k)
            reg,reg_gradient=self.device.penalty(k)
            g+=self.ridge*reg_gradient
        g[0]+=2*self.ridge*physical_mean*self.mean_weight
        value+=self.ridge*(np.sum(physical_mean**2*self.mean_weight)+reg)
        gm = self.mean_gradient(g[0], p, m)
        return value,np.r_[gm.ravel(),(self.tangent(g[1:])@self.whiten).ravel()]

    def curvature(self, k):
        """Check the final direction in double precision on the original data."""
        f, y = self.f, self.y.T
        acts = k @ f.T

        def apply(vec):
            v = self.tangent(vec.reshape(self.n, self.nf)) * self.units
            vreg = np.einsum("a,anf->nf", np.einsum("anf,nf->a", k, v), k) + ((k @ v.T) @ k).sum(axis=0)
            pred = v @ f.T
            dots = np.einsum("ant,nt->at", acts, pred)
            out = 2 * (np.einsum("at,ant->nt", dots, acts) - (y * pred).sum(axis=0) * y) @ f
            out += self.ridge * vreg
            return self.tangent(out * self.units).ravel()

        return LinearOperator((self.n*self.nf, self.n*self.nf), matvec=apply, dtype=float)

    def moment_gradient(self, p, physical, k, statistics):
        raw_loss, hessian = statistics.gradient(k, blocked=self.blocked)
        flat = k.reshape(len(k), -1)
        g = (2. * (hessian @ flat.T).T).reshape(k.shape)
        mean = k[0]
        data_residual = self.f @ mean.T - self.y
        value = raw_loss + np.sum(data_residual ** 2) + self.ridge * np.sum(mean ** 2 * self.mean_weight)
        g[0] += 2. * (data_residual.T @ self.f + self.ridge * mean * self.mean_weight)
        gm = self.mean_gradient(g[0], p, physical)
        gradient = np.r_[gm.ravel(), (self.tangent(g[1:]) @ self.whiten).ravel()]
        return value, gradient, hessian

    def normal_curvature(self, hessian, whiten):
        def apply(vec):
            a = vec.reshape(self.n, self.nf)
            v = self.tangent(a @ self.whiten) if whiten else self.tangent(a) * self.units
            result = (hessian @ v.ravel()).reshape(self.n, self.nf)
            return (self.tangent(result) @ self.whiten if whiten else
                    self.tangent(result * self.units)).ravel()
        return LinearOperator(hessian.shape, matvec=apply, dtype=float)

    def mean_quadratic_step(self,m,g):
        # A metric projection for a search direction. The curvature of the
        # first-moment loss accounts for the correlations between link states.
        s=self.metric_scales
        rhs=(m*s)@self.metric-g/s/4
        slots = self.columns
        def rows(eta):
            h=rhs.copy()
            if self.conserve:
                h[:, slots] -= self.weights * eta
            targets=solve_triangular(self.metric_factor,h.T,lower=True,check_finite=False).T
            z=np.stack([nnls(self.metric_factor.T,row)[0] for row in targets])
            return z,h
        if not self.conserve:
            return rows(None)[0]/s
        eta=self.eq_dual.copy()
        for _ in range(25):
            z,h=rows(eta)
            grad = s[slots] - np.sum(self.weights * z[:, slots], axis=0)
            # A loose equality solve can stall the projected mean gradient
            # at an active bound on the small, tightly checked problems.
            if np.max(np.abs(grad)/s[slots]) < (1.e-12 if self.compact else 1.e-8):
                self.eq_dual=eta
                out=z/s
                out[:,slots]=self.project_columns(out[:,slots])
                return out
            H=np.zeros((len(slots),len(slots)))
            slot_map=np.full(self.n+self.m,-1)
            slot_map[slots]=np.arange(len(slots))
            for row_index, row in enumerate(z):
                free=np.flatnonzero(row>1e-12)
                sel=np.flatnonzero(slot_map[free]>=0)
                if len(sel):
                    small=cho_factor(self.metric[np.ix_(free,free)],lower=True,check_finite=False)
                    subset=cho_solve(small,np.eye(len(free))[:,sel],check_finite=False)[sel]
                    idx=slot_map[free[sel]]
                    weights = self.weights[row_index, idx]
                    H[np.ix_(idx, idx)] += weights[:, None] * subset * weights
            H.flat[::len(slots)+1]+=1e-7*max(1.,np.max(H.diagonal()))
            direction=np.linalg.solve(H,-grad)
            slope=grad@direction
            val=.5*np.sum(h*z)+s[slots]@eta
            length=1.
            for _ in range(24):
                trial=eta+length*direction
                zz,hh=rows(trial)
                if .5*np.sum(hh*zz)+s[slots]@trial<=val+.01*length*slope+1e-12:
                    eta=trial
                    break
                length*=.5
            else:
                break
        # A feasible metric projection remains available on a degenerate face.
        z=m*s
        dual=np.zeros_like(z)
        rho=.025
        inv=np.linalg.inv(self.metric+rho*np.eye(self.n+self.m))
        for it in range(600):
            value=(rhs+rho*(z-dual))@inv
            tmp=1.6*value-.6*z+dual
            new=np.maximum(tmp,0.)
            if self.conserve:
                cols=tmp[:, self.columns]/s[self.columns]
                new[:, self.columns]=self.project_columns(cols)*s[self.columns]
            dual=tmp-new
            if it%10==9 and np.linalg.norm(new-z)<2.e-6*max(1.,np.linalg.norm(z)):
                z=new
                break
            z=new
        return z/s

    def refine_mean(self,x,iterations):
        _,m,k=self.decode(x)
        dev=k[1:]
        obs = self.mean_function(dev)
        def evaluate(physical):
            mat=physical@self.basis
            cost,g=obs(mat)
            base=(mat*mat).sum()*mat+mat@mat.T@mat
            cross=np.einsum("a,anf->nf",np.einsum("anf,nf->a",dev,mat),dev)
            cross+=((dev@mat.T)@dev).sum(axis=0)
            cost+=self.ridge*np.sum(mat*(self.mean_weight*mat+base/2+cross))
            return cost,(g+2*self.ridge*(mat*self.mean_weight+base+cross))@self.basis.T
        value,g=evaluate(m)
        for j in range(iterations):
            step=self.mean_quadratic_step(m,g)-m
            slope=np.sum(step*g)
            if slope >= (-1.e-14 if self.small else -1.e-8):
                break
            length=1.
            while length>1.e-5:
                trial=m+length*step
                new,new_g=evaluate(trial)
                if new <= value + min(-1.e-15 if self.small else -1.e-9, .001*length*slope):
                    m,value,g=trial,new,new_g
                    break
                length*=.5
            else:
                break
        return np.r_[(m*self.colscale).ravel(),x[self.width:]]

    def refine_covariance(self, x, iterations):
        """Polish all current factors together in their local data metrics."""
        p, _, k = self.decode(x)
        rank = len(k) - 1
        if not rank:
            return x
        factors = k[1:]
        flat = factors.reshape(rank, -1)
        energy = (factors @ self.gram).reshape(rank, -1) @ flat.T
        rot = eigh(energy)[1].T
        factors = (rot @ flat).reshape(rank, self.n, self.nf)
        weights = np.empty((len(self.f), rank))
        for start in range(0, len(self.f), 512):
            block = self.f[start:start + 512]
            acts = (block @ factors.reshape(rank * self.n, self.nf).T).reshape(len(block), rank, self.n)
            weights[start:start + len(block)] = 4. * np.sum(acts ** 2, axis=2)
        metric = (weights.T[:, None, :] * self.f.T[None]) @ self.f
        damping = 2. * self.ridge * np.sum(factors ** 2, axis=(1, 2)) + .0005
        metric += damping[:, None, None] * np.eye(self.nf)
        L = np.linalg.cholesky(metric)
        inverse = np.linalg.inv(L)

        def encode(z):
            physical = self.tangent(z.reshape(rank, self.n, self.nf) @ inverse)
            return np.r_[p.ravel(), (physical @ self.unwhiten).ravel()]

        def objective(z):
            value, gradient = self.loss(encode(z))
            physical = gradient[self.width:].reshape(rank, self.n, self.nf) @ self.unwhiten
            return value, (physical @ inverse.transpose(0, 2, 1)).ravel()

        result = minimize(objective, (factors @ L).ravel(), method="L-BFGS-B", jac=True,
                          options=dict(maxiter=iterations, maxcor=8, gtol=1e-7,
                                       ftol=5e-13, maxls=20))
        return encode(result.x)

    def solve_subspace(self,verbose=False,initial=None,checkpoint=None,
                       gradient_tolerance=.006, curvature_relative_tolerance=4e-6,
                       use_normal_subspace=False, statistics=None, resume=None, save_start=None):
        """Return the mean, stack of mean and covariance factors, and diagnostics.

        Diagnostics are rank, projected-gradient norm, estimated least curvature,
        objective and target norm squared. The Ritz test is a numerical diagnostic.
        Pass shared statistics for two fits to the same prefix. The optional
        restart tuple records an iteration boundary before any mean refinement.
        """
        if (not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0.
                or not np.isfinite(curvature_relative_tolerance) or curvature_relative_tolerance <= 0.):
            raise ValueError("Both convergence tolerances must be positive and finite.")
        if statistics is None:
            statistics = DenseMomentStatistics(self.f, self.y, self.ridge)
        else:
            statistics.check(self.f, self.y, self.ridge)
        compact = self.compact
        normal_root = statistics.normal_root() if use_normal_subspace or compact else None
        max_iterations = 500 if compact else 250
        x = self.initial.ravel().copy() if initial is None else initial
        first = 0
        if resume is not None:
            first, x, dual = resume
            if (initial is not None or not 0 <= first < max_iterations or x.ndim != 1 or len(x) < self.width
                    or (len(x) - self.width) % (self.n * self.nf) or dual.shape != self.eq_dual.shape
                    or not np.isfinite(x).all() or not np.isfinite(dual).all()):
                raise ValueError("Invalid covariance-subspace restart.")
            self.eq_dual = dual.copy()
        seed=np.random.default_rng(712).normal(size=self.n*self.nf)
        start=monotonic()
        limit=curvature_relative_tolerance*self.yy
        for iteration in range(first, max_iterations):
            if save_start is not None:
                save_start(iteration, x, self.eq_dual)
            x=self.refine_mean(x,iterations=12 if iteration==0 else 6)
            p,m,k=self.decode(x)
            value,g,hessian=self.moment_gradient(p,m,k,statistics)
            gm=np.minimum(p.ravel(),g[:self.width])
            mean_pg=np.max(np.abs(gm))
            factor_pg=np.max(np.abs(g[self.width:]),initial=0.)
            pg=max(mean_pg,factor_pg)
            op=self.normal_curvature(hessian,False)
            # Shift the spectrum to retain an absolute Ritz residual tolerance
            # even when several eigenvalues are close to zero.
            shifted=LinearOperator(op.shape,matvec=lambda v: op@v-v,dtype=float)
            v,V=_smallest_directions(shifted, 1, v0=seed, tol=1.e-11 if self.small else 1.e-3)
            v+=1.
            if not self.small and (abs(v[0] + limit) < .002
                                   or (pg < gradient_tolerance and v[0] >= -limit)):
                # Refine a possible stopping direction before the independent
                # check on raw observations, including for short trajectories.
                tol = np.clip(.001 * limit / max(1., abs(v[0] - 1.)), 1.e-12, 1.e-6)
                v, V = _smallest_directions(shifted, 1, v0=V[:, 0], tol=tol, maxiter=2400)
                v += 1.
            self.last_minimum_vector=V[:,0].copy()
            record=np.array([len(k)-1,pg,v[0],value,self.yy])
            if not np.isfinite(record).all():
                raise ArithmeticError("Nonfinite covariance subspace diagnostics.")
            if checkpoint is not None:
                checkpoint(x,record)
            if verbose:
                print(f"Subspace iteration {iteration}, covariance rank {len(k)-1}, "
                      f"loss {value:.6f}, gradients {mean_pg:.5g}/{factor_pg:.5g}, "
                      f"curvature {v[0]:.5g}, elapsed {monotonic()-start:.1f} s",flush=True)
            if pg < gradient_tolerance and v[0] >= -limit:
                self.final_iterate = x
                return k[0], k, record
            # Small problems can afford a further PSD subspace solve when
            # curvature passes but the factor gradient has not converged.
            expand_factors = (factor_pg >= gradient_tolerance if compact else factor_pg > .0003)
            if v[0]>=-limit and not (compact and expand_factors):
                del shifted, op, hessian
                if factor_pg>=gradient_tolerance:
                    # Update every factor after the physical cone has no
                    # significant negative-gradient direction left to add.
                    x=self.refine_covariance(x,iterations=20)
                else:
                    x=self.refine_mean(x,iterations=20)
                continue
            directions=[k[1:]]
            if v[0]<-limit:
                # ARPACK requires strictly fewer vectors than the operator dimension.
                block_size = min(12 if len(k) <= 12 else 8 if len(k) <= 24 else 5, op.shape[0] - 1)
                v,V=_smallest_directions(shifted, block_size, v0=V[:,0], tol=1.e-10 if self.small else 3.e-3)
                v+=1.
                physical=self.tangent(V[:,v<-.25*limit].T.reshape(-1,self.n,self.nf))*self.units
                directions.append(physical)
                wc=self.normal_curvature(hessian,True)
                shifted_white=LinearOperator(op.shape,matvec=lambda v:wc@v-v,dtype=float)
                ew, ev = _smallest_directions(shifted_white, min(block_size + 1, op.shape[0] - 1),
                                              v0=seed, tol=1.e-10 if self.small else 1.e-4, maxiter=1600)
                ew+=1.
                dirs=self.tangent(ev[:,ew<-1e-7].T.reshape(-1,self.n,self.nf)@self.whiten)
                directions.append(dirs)
                del wc, shifted_white
            del shifted, op
            if len(k)>1 and expand_factors:
                # Enlarge the span in directions that reduce the full-data
                # gradient of the current factors, including weakly excited links.
                d=k[1:]
                r=len(d)
                grad=self.tangent(g[self.width:].reshape(r,self.n,self.nf)@self.unwhiten)
                weight=np.empty((len(self.f),r))
                for pos in range(0,len(self.f),1000):
                    f=self.f[pos:pos+1000]
                    act=(f@d.reshape(r*self.n,self.nf).T).reshape(len(f),r,self.n)
                    weight[pos:pos+len(f)]=4*np.sum(act**2,axis=2)
                metric=(weight.T[:,None,:]*self.f.T[None])@self.f
                penalty=2*self.ridge*np.sum(d**2,axis=(1,2))+.0005
                metric+=penalty[:,None,None]*np.eye(self.nf)
                descent=self.tangent(grad@np.linalg.inv(metric)).reshape(r,-1)
                mags,vec=eigh(descent@descent.T)
                chosen=vec[:,mags>max(1e-15,mags[-1]*1e-12)][:,-8:].T
                directions.append((chosen@descent).reshape(-1,self.n,self.nf))
            all_dirs=np.concatenate(directions)
            if len(all_dirs):
                # Normalize new columns without changing their span.
                new=all_dirs[len(k)-1:]
                if len(new):
                    new/=np.maximum(1e-15,np.linalg.norm(new,axis=(1,2)))[:,None,None]
                D=optimize_covariance(self.f,self.y,k[0],all_dirs,self.ridge,previous=k[1:],
                                      normal_root=normal_root,gradient=hessian)
                x=np.r_[p.ravel(),(D@self.unwhiten).ravel()]
            else:
                x=self.refine_mean(x,iterations=20)
            del hessian
        raise ArithmeticError("Dense subspace fit did not satisfy the full-space stopping tests.")


def check_diagnostics(pg, rayleigh, residual, yy, *, gradient_tolerance, curvature_relative_tolerance):
    """Numerical stationarity and Ritz checks, not a rigorous eigenvalue bound."""
    if (not np.isfinite([pg, rayleigh, residual, yy]).all() or min(pg, residual, yy) < 0.
            or pg >= 1.05 * gradient_tolerance):
        raise ArithmeticError("Invalid double-precision subspace diagnostics.")
    # A small residual locates a nearby eigenvalue, without excluding lower ones.
    if rayleigh - residual < -1.0125 * curvature_relative_tolerance * yy:
        raise ArithmeticError("The double-precision curvature diagnostic failed.")


def verify_subspace_fit(learner, iterate, mean, diagnostics, *,
                        gradient_tolerance=.006, curvature_relative_tolerance=4.e-6):
    """Recheck a fit on all original transitions in double precision."""
    # Reuse the float64 data without changing the fitted solver's device.
    check = copy(learner)
    check.device = None
    p, physical, factors = check.decode(iterate)
    if not np.isfinite(physical).all() or physical.min() < 0.:
        raise ArithmeticError("The physical mean must be finite and nonnegative.")
    np.testing.assert_allclose(mean, physical @ check.basis, rtol=1e-12, atol=1e-13, equal_nan=False)

    exact, grad = check.loss(iterate)
    np.testing.assert_allclose(diagnostics[3], exact, rtol=5e-6, atol=2e-5, equal_nan=False)
    grad[:check.width] = np.minimum(p.ravel(), grad[:check.width])
    max_projected_gradient = np.max(np.abs(grad))
    vector = check.last_minimum_vector / np.linalg.norm(check.last_minimum_vector)
    applied = check.curvature(factors) @ vector
    rayleigh = applied @ vector
    eigen_residual = np.linalg.norm(applied - rayleigh * vector)
    check_diagnostics(max_projected_gradient, rayleigh, eigen_residual, check.yy,
                      gradient_tolerance=gradient_tolerance,
                      curvature_relative_tolerance=curvature_relative_tolerance)
    return exact, max_projected_gradient, rayleigh, eigen_residual


class SymmetricCoordinates:
    def __init__(self, dimension):
        self.i, self.j, self.scale, self.index = symmetric_indices(dimension)

    def observations(self, x):
        return np.ascontiguousarray(x[:, self.i] * x[:, self.j] * self.scale)


class DenseMomentStatistics:
    """Prefix statistics shared by the conserving and unconstrained regressions.

    Extend only after both methods finish a budget. Each transition and the
    ridge are counted exactly once, including when completed budgets are skipped.
    """

    def __init__(self, features, responses, ridge, *, stop=None):
        features, responses = np.asarray(features, dtype=float), np.asarray(responses, dtype=float)
        if (features.ndim != 2 or responses.ndim != 2 or len(features) != len(responses)
                or not np.isfinite(features).all() or not np.isfinite(responses).all()
                or not np.isfinite(ridge) or ridge <= 0.):
            raise ValueError("Expected paired finite observations and a positive ridge.")
        self.features, self.responses, self.ridge = features, responses, ridge
        self.inputs = SymmetricCoordinates(features.shape[1])
        self.outputs = SymmetricCoordinates(responses.shape[1])
        nf, no = len(self.inputs.i), len(self.outputs.i)
        self.gram = np.zeros((nf, nf))
        self.gram.flat[::nf + 1] = ridge
        self.rhs = np.zeros((no, nf))
        self.count = 0
        self.target_norm = 0.
        self.extend(len(features) if stop is None else stop)

    def extend(self, stop):
        if not self.count < stop <= len(self.features) or len(self.features) != len(self.responses):
            raise ValueError("Expected a longer prefix of paired observations.")
        self._root = None
        for start in range(self.count, stop, 1024):
            span = slice(start, min(stop, start + 1024))
            a = self.inputs.observations(self.features[span])
            b = self.outputs.observations(self.responses[span])
            self.gram += a.T @ a
            self.rhs += b.T @ a
            self.target_norm += np.sum(np.sum(self.responses[span] ** 2, axis=1) ** 2)
        self.count = stop

    def check(self, features, responses, ridge):
        if (self.ridge != ridge or not np.array_equal(self.features[:self.count], features)
                or not np.array_equal(self.responses[:self.count], responses)):
            raise ValueError("Subspace statistics and observations do not match.")

    def normal_root(self):
        if self._root is None:
            metric = self.gram.copy()
            metric.flat[::len(metric) + 1] -= .5 * self.ridge
            self._root = np.linalg.cholesky(metric)
        return self._root

    def raw_map(self, factors):
        ins, outs = self.inputs, self.outputs
        rank, n, f = factors.shape
        transfer = np.empty_like(self.rhs)
        for i in range(n):
            product = factors[:, i].T @ factors[:, i:].reshape(rank, -1)
            cross = product.reshape(f, n - i, f).transpose(1, 0, 2)
            rows = outs.index[i, i:]
            transfer[rows] = (.5 * (cross[:, ins.i, ins.j] + cross[:, ins.j, ins.i])
                              * ins.scale * outs.scale[rows, None])
        return transfer

    def gradient(self, factors, *, blocked=False):
        """Return loss and its symmetric gradient, optionally storing only upper blocks."""
        ins, outs = self.inputs, self.outputs
        _, n, f = factors.shape
        transfer = self.raw_map(factors)
        residual = transfer @ self.gram
        residual -= self.rhs
        loss = self.target_norm + np.einsum("ij,ij->", transfer, residual - self.rhs)
        del transfer

        def block(i, start):
            rows = outs.index[i, start:]
            entries = residual[rows] / outs.scale[rows, None] / ins.scale
            return 2. * entries[:, ins.index].transpose(1, 0, 2)

        size = n * f
        if not blocked:
            adjoint = np.empty((n, f, n, f))
            for i in range(n):
                adjoint[i] = block(i, 0)
            return loss, adjoint.reshape(size, size)

        # Each row of f-by-f blocks is stored from its diagonal onward.
        # The lower half is applied by transposition, avoiding a full
        # (n*f)-by-(n*f) allocation during the repeated curvature checks.
        upper = [block(i, i).reshape(f, -1) for i in range(n)]

        def multiply(values):
            result = np.zeros_like(values, dtype=float)
            for i, row in enumerate(upper):
                start, stop = i * f, (i + 1) * f
                result[start:stop] += row @ values[start:]
                if stop < size:
                    result[stop:] += row[:, f:].T @ values[start:stop]
            return result

        return loss, LinearOperator((size, size), matvec=multiply, matmat=multiply,
                                    rmatvec=multiply, dtype=float)


def symmetric_indices(order):
    i, j, scale = symmetric_pairs(order, diagonal_first=False)
    index = np.empty((order, order), dtype=np.intp)
    index[i, j] = index[j, i] = np.arange(len(i))
    return i, j, scale, index


def regularizer(basis):
    """Gram of the raw-moment maps on symmetric input matrices."""
    r,n,f=basis.shape
    i,j,scale,_=symmetric_indices(r)
    a,b=i[:,None],j[:,None]
    c,d=i[None,:],j[None,:]
    flat=basis.reshape(r,-1)
    products=(basis.reshape(r*n,f)@basis.reshape(r*n,f).T).reshape(r,n,r,n)
    products=products.transpose(0,2,1,3).reshape(r*r,n*n)
    inner=flat@flat.T
    cross=products@products.T
    gram=inner[a,c]*inner[b,d]+inner[a,d]*inner[b,c]
    gram+=cross[a*r+d,c*r+b]+cross[a*r+c,d*r+b]
    return .25*scale[:,None]*scale*gram


def sufficient(f,y,m,basis):
    r,n,nf=basis.shape
    i,j,w,lookup=symmetric_indices(r)
    gram=np.zeros((len(i),len(i)))
    rhs=np.zeros((r,r))
    for start in range(0,len(f),1024):
        x=f[start:start+1024]
        a=(x@basis.reshape(r*n,nf).T).reshape(len(x),r,n)
        inner=a@a.transpose(0,2,1)
        z=np.ascontiguousarray(inner[:,i,j])
        gram+=z.T@z
        obs=(a@y[start:start+len(x),:,None])[:,:,0]
        avg=(a@(x@m.T)[:,:,None])[:,:,0]
        rhs+=obs.T@obs-avg.T@avg
    a,b=i[:,None],j[:,None]
    c,d=i[None,:],j[None,:]
    H=.5*(w[:,None]*w)*(gram[lookup[a,c],lookup[b,d]]+gram[lookup[a,d],lookup[b,c]])
    return H,rhs[i,j]*w


def normal_subspace_gram(basis, root, ridge):
    """Pull the observed-plus-ridge quadratic back to the covariance subspace.

    For E_ab = D_a' D_b, f' E_ab f depends on its symmetric part. Its
    skew part enters the operator ridge through tr(E_ac E_bd).
    """
    rank,_,width=basis.shape
    i,j,weights,lookup=symmetric_indices(rank)
    left,right,scales,_=symmetric_indices(width)
    off=left!=right
    sym=np.empty((len(i),len(left)))
    skew=np.empty((len(i),int(off.sum())))
    trace=np.empty(len(i))
    for start in range(0,len(i),64):
        sl=slice(start,start+64)
        product=basis[i[sl]].transpose(0,2,1)@basis[j[sl]]
        upper,lower=product[:,left,right],product[:,right,left]
        sym[sl]=.5*(upper+lower)*scales
        skew[sl]=(upper[:,off]-lower[:,off])/np.sqrt(2.)
        trace[sl]=np.trace(product,axis1=1,axis2=2)
    transformed=sym@root
    del sym
    even=transformed@transformed.T
    del transformed
    even+=.5*ridge*trace[:,None]*trace
    odd=skew@skew.T
    odd*=.5*ridge
    del skew

    def paired(a,b,c,d):
        ab,cd=lookup[a,b],lookup[c,d]
        # Reversing an ordered pair reverses the sign of its skew part.
        return even[ab,cd]-np.where((a>b)==(c>d),odd[ab,cd],-odd[ab,cd])

    gram=np.empty_like(even)
    c,d=i[None,:],j[None,:]
    for start in range(0,len(i),64):
        sl=slice(start,start+64)
        a,b=i[sl,None],j[sl,None]
        gram[sl]=.5*weights[sl,None]*weights*(paired(a,c,b,d)+paired(a,d,b,c))
    return gram


def solve_small(gram,rhs,cov):
    """Solve the reduced PSD quadratic by ADMM in orthonormal symmetric coordinates."""
    r=len(cov)
    i,j,w,index=symmetric_indices(r)
    def unpack(s):
        return (s/w)[index]
    z=cov.copy()
    dual=np.zeros_like(z)
    rho=max(1e-9,float(np.median(gram.diagonal())))
    factor=None
    target=max(1e-9,2e-7*np.linalg.norm(rhs))
    for step in range(8000):
        if factor is None:
            # Reuse the Fortran-contiguous copy for the Cholesky factor.
            shifted=np.array(gram,order="F",copy=True)
            shifted.flat[::len(rhs)+1]+=rho
            factor=cho_factor(shifted,lower=True,check_finite=False,overwrite_a=True)
            del shifted
        s=cho_solve(factor,rhs+rho*(z-dual)[i,j]*w,check_finite=False)
        square=unpack(s)
        relax=1.6*square-.6*z
        vals,q=eigh(relax+dual,check_finite=False)
        new=(q*np.maximum(vals,0.))@q.T
        dual+=relax-new
        primal=np.linalg.norm(square-new)
        stationarity=rho*np.linalg.norm(new-z)
        z=new
        lp=1e-7+2e-7*np.linalg.norm(z)
        if primal<=lp and stationarity<=target:
            return z
        if step%30==29:
            ratio=(primal/lp)/max(stationarity/target,1e-15)
            change=2. if ratio>8 else .5 if ratio<.125 else 1.
            if change!=1.:
                rho*=change
                dual/=change
                factor=None
    raise ArithmeticError(f"Reduced covariance solve residuals {primal/lp:g}, {stationarity/target:g}")


def optimize_covariance(f,y,mean,directions,ridge,previous,*,normal_root,gradient):
    """Fit the PSD covariance on this span before checking the entire cone."""
    r,n,nf=directions.shape
    flat=directions.reshape(r,-1)
    vals,q=eigh(flat@flat.T)
    keep=vals>max(vals[-1]*1.e-13,1.e-14)
    if not keep.any():
        return directions[:0]
    basis=((q[:,keep]/np.sqrt(vals[keep])).T@flat).reshape(-1,n,nf)
    # Rotating by empirical energy and scaling the diagonal directions
    # condition the small SDP without changing the covariance span.
    energies=(basis@(f.T@f)).reshape(len(basis),-1)@basis.reshape(len(basis),-1).T
    rotation=eigh(energies)[1]
    basis=(rotation.T@basis.reshape(len(basis),-1)).reshape(-1,n,nf)
    r=len(basis)
    i,j,scale,lookup=symmetric_indices(r)
    initial_flat=previous.reshape(len(previous),n*nf)
    projected=initial_flat@basis.reshape(r,-1).T
    if normal_root is None:
        H,b=sufficient(f,y,mean,basis)
        reg=regularizer(np.concatenate((basis,mean[None])))
        select=symmetric_indices(r+1)[3][i,j]
        H+=ridge*reg[np.ix_(select,select)]
        b-=ridge*reg[select,-1]
    else:
        # The gradient at the known feasible covariance fixes the linear term.
        H=normal_subspace_gram(basis,normal_root,ridge)
        flat_basis=basis.reshape(r,-1)
        g=flat_basis@(gradient@flat_basis.T)
        b=H@(scale*(projected.T@projected)[i,j])-.5*scale*g[i,j]
    scales=np.maximum(H.diagonal()[lookup.diagonal()],1e-18)**(-.25)
    s=scales[i]*scales[j]
    H*=s[:,None]*s
    b*=s
    projection=projected/scales
    W=solve_small(H,b,projection.T@projection)
    val,q=eigh(W)
    keep=val>max(1e-14,val[-1]*1e-13)
    return ((np.sqrt(val[keep])[:,None]*q[:,keep].T*scales)@basis.reshape(r,-1)).reshape(-1,n,nf)
