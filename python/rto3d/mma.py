"""Method of Moving Asymptotes (MMA) optimizer (Krister Svanberg 2007/2008)."""

from __future__ import annotations

from typing import Tuple
import numpy as np


def _subsolv(
    m: int,
    n: int,
    epsimin: float,
    low: np.ndarray,
    upp: np.ndarray,
    alfa: np.ndarray,
    beta: np.ndarray,
    p0: np.ndarray,
    q0: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    a0: float,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """Primal-dual interior-point solver for the MMA convex subproblem."""
    een = np.ones(n, dtype=np.float64)
    eem = np.ones(m, dtype=np.float64)
    epsi = 1.0
    epsvecn = epsi * een
    epsvecm = epsi * eem

    x = 0.5 * (alfa + beta)
    y = eem.copy()
    z = 1.0
    lam = eem.copy()
    xsi = np.maximum(1.0, 1.0 / np.maximum(x - alfa, 1e-12))
    eta = np.maximum(1.0, 1.0 / np.maximum(beta - x, 1e-12))
    mu = np.maximum(1.0, 0.5 * c)
    zet = 1.0
    s = eem.copy()

    itera = 0
    while epsi > epsimin:
        epsvecn = epsi * een
        epsvecm = epsi * eem
        ux1 = upp - x
        xl1 = x - low
        ux2 = ux1 * ux1
        xl2 = xl1 * xl1
        uxinv1 = 1.0 / ux1
        xlinv1 = 1.0 / xl1

        plam = p0 + P.T @ lam
        qlam = q0 + Q.T @ lam
        gvec = P @ uxinv1 + Q @ xlinv1
        dpsidx = plam / ux2 - qlam / xl2

        rex = dpsidx - xsi + eta
        rey = c + d * y - mu - lam
        rez = a0 - zet - float(np.dot(a, lam))
        relam = gvec - a * z - y + s - b
        rexsi = xsi * (x - alfa) - epsvecn
        reeta = eta * (beta - x) - epsvecn
        remu = mu * y - epsvecm
        rezet = zet * z - epsi
        res = lam * s - epsvecm

        residu = np.concatenate([rex, rey, [rez], relam, rexsi, reeta, remu, [rezet], res])
        residunorm = float(np.linalg.norm(residu))
        residumax = float(np.max(np.abs(residu)))

        ittt = 0
        while residumax > 0.9 * epsi and ittt < 200:
            ittt += 1
            itera += 1

            ux1 = upp - x
            xl1 = x - low
            ux2 = ux1 * ux1
            xl2 = xl1 * xl1
            ux3 = ux1 * ux2
            xl3 = xl1 * xl2
            uxinv1 = 1.0 / ux1
            xlinv1 = 1.0 / xl1
            uxinv2 = 1.0 / ux2
            xlinv2 = 1.0 / xl2

            plam = p0 + P.T @ lam
            qlam = q0 + Q.T @ lam
            gvec = P @ uxinv1 + Q @ xlinv1
            GG = P * uxinv2[None, :] - Q * xlinv2[None, :]
            dpsidx = plam / ux2 - qlam / xl2

            delx = dpsidx - epsvecn / (x - alfa) + epsvecn / (beta - x)
            dely = c + d * y - lam - epsvecm / y
            delz = a0 - float(np.dot(a, lam)) - epsi / z
            dellam = gvec - a * z - y - b + epsvecm / lam

            diagx = 2.0 * (plam / ux3 + qlam / xl3) + xsi / (x - alfa) + eta / (beta - x)
            diagxinv = 1.0 / diagx
            diagy = d + mu / y
            diagyinv = 1.0 / diagy
            diaglam = s / lam
            diaglamyi = diaglam + diagyinv

            if m < n:
                blam = dellam + dely / diagy - GG @ (delx * diagxinv)
                bb = np.concatenate([blam, [delz]])
                Alam = np.diag(diaglamyi) + (GG * diagxinv[None, :]) @ GG.T
                AA = np.zeros((m + 1, m + 1), dtype=np.float64)
                AA[:m, :m] = Alam
                AA[:m, m] = a
                AA[m, :m] = a
                AA[m, m] = -zet / z
                solut = np.linalg.solve(AA, bb)
                dlam = solut[:m]
                dz = float(solut[m])
                dx = -delx * diagxinv - (GG.T @ dlam) * diagxinv
            else:
                diaglamyiinv = 1.0 / diaglamyi
                dellamyi = dellam + dely / diagy
                Axx = np.diag(diagx) + GG.T @ (diaglamyiinv[:, None] * GG)
                azz = zet / z + float(np.dot(a, a * diaglamyiinv))
                axz = -GG.T @ (a * diaglamyiinv)
                bx = delx + GG.T @ (dellamyi * diaglamyiinv)
                bz = delz - float(np.dot(a, dellamyi * diaglamyiinv))
                AA = np.zeros((n + 1, n + 1), dtype=np.float64)
                AA[:n, :n] = Axx
                AA[:n, n] = axz
                AA[n, :n] = axz
                AA[n, n] = azz
                solut = np.linalg.solve(AA, -np.concatenate([bx, [bz]]))
                dx = solut[:n]
                dz = float(solut[n])
                dlam = (GG @ dx) * diaglamyiinv - dz * (a * diaglamyiinv) + dellamyi * diaglamyiinv

            dy = -dely / diagy + dlam / diagy
            dxsi = -xsi + epsvecn / (x - alfa) - (xsi * dx) / (x - alfa)
            deta = -eta + epsvecn / (beta - x) + (eta * dx) / (beta - x)
            dmu = -mu + epsvecm / y - (mu * dy) / y
            dzet = -zet + epsi / z - zet * dz / z
            ds = -s + epsvecm / lam - (s * dlam) / lam

            xx = np.concatenate([y, [z], lam, xsi, eta, mu, [zet], s])
            dxx = np.concatenate([dy, [dz], dlam, dxsi, deta, dmu, [dzet], ds])

            stepxx = -1.01 * dxx / xx
            stmxx = float(np.max(stepxx))
            stepalfa = -1.01 * dx / (x - alfa)
            stmalfa = float(np.max(stepalfa))
            stepbeta = 1.01 * dx / (beta - x)
            stmbeta = float(np.max(stepbeta))
            stmalbe = max(stmalfa, stmbeta)
            stmalbexx = max(stmalbe, stmxx)
            stminv = max(stmalbexx, 1.0)
            steg = 1.0 / stminv

            xold = x.copy()
            yold = y.copy()
            zold = z
            lamold = lam.copy()
            xsiold = xsi.copy()
            etaold = eta.copy()
            muold = mu.copy()
            zetold = zet
            sold = s.copy()

            itto = 0
            resinew = 2.0 * residunorm
            while resinew > residunorm and itto < 50:
                itto += 1
                x = xold + steg * dx
                y = yold + steg * dy
                z = zold + steg * dz
                lam = lamold + steg * dlam
                xsi = xsiold + steg * dxsi
                eta = etaold + steg * deta
                mu = muold + steg * dmu
                zet = zetold + steg * dzet
                s = sold + steg * ds

                ux1 = upp - x
                xl1 = x - low
                ux2 = ux1 * ux1
                xl2 = xl1 * xl1
                uxinv1 = 1.0 / ux1
                xlinv1 = 1.0 / xl1

                plam = p0 + P.T @ lam
                qlam = q0 + Q.T @ lam
                gvec = P @ uxinv1 + Q @ xlinv1
                dpsidx = plam / ux2 - qlam / xl2

                rex = dpsidx - xsi + eta
                rey = c + d * y - mu - lam
                rez = a0 - zet - float(np.dot(a, lam))
                relam = gvec - a * z - y + s - b
                rexsi = xsi * (x - alfa) - epsvecn
                reeta = eta * (beta - x) - epsvecn
                remu = mu * y - epsvecm
                rezet = zet * z - epsi
                res = lam * s - epsvecm

                residu = np.concatenate([rex, rey, [rez], relam, rexsi, reeta, remu, [rezet], res])
                resinew = float(np.linalg.norm(residu))
                steg *= 0.5

            residunorm = resinew
            residumax = float(np.max(np.abs(residu)))

        if ittt > 198:
            break
        epsi *= 0.1

    return x


def mmasub(
    m: int,
    n: int,
    iter_num: int,
    xval: np.ndarray,
    xmin: np.ndarray,
    xmax: np.ndarray,
    xold1: np.ndarray,
    xold2: np.ndarray,
    f0val: float,
    df0dx: np.ndarray,
    fval: np.ndarray,
    dfdx: np.ndarray,
    low: np.ndarray,
    upp: np.ndarray,
    a0: float = 1.0,
    a: np.ndarray | None = None,
    c: np.ndarray | None = None,
    d: np.ndarray | None = None,
    move: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform one MMA iteration and return (xmma, low_new, upp_new)."""
    epsimin = 1e-7
    raa0 = 1e-5
    albefa = 0.1
    asyinit = 0.5
    asyincr = 1.2
    asydecr = 0.7

    if a is None:
        a = np.zeros(m, dtype=np.float64)
    if c is None:
        c = np.full(m, 1000.0, dtype=np.float64)
    if d is None:
        d = np.zeros(m, dtype=np.float64)

    xmami = np.maximum(xmax - xmin, 1e-5)

    if iter_num < 3:
        low_new = xval - asyinit * xmami
        upp_new = xval + asyinit * xmami
    else:
        zzz = (xval - xold1) * (xold1 - xold2)
        factor = np.ones(n, dtype=np.float64)
        factor[zzz > 0.0] = asyincr
        factor[zzz < 0.0] = asydecr
        low_new = xval - factor * (xold1 - low)
        upp_new = xval + factor * (upp - xold1)
        lowmin = xval - 10.0 * xmami
        lowmax = xval - 0.01 * xmami
        uppmin = xval + 0.01 * xmami
        uppmax = xval + 10.0 * xmami
        low_new = np.clip(low_new, lowmin, lowmax)
        upp_new = np.clip(upp_new, uppmin, uppmax)

    zzz1 = low_new + albefa * (xval - low_new)
    zzz2 = xval - move * (xmax - xmin)
    alfa = np.maximum(np.maximum(zzz1, zzz2), xmin)

    zzz1 = upp_new - albefa * (upp_new - xval)
    zzz2 = xval + move * (xmax - xmin)
    beta = np.minimum(np.minimum(zzz1, zzz2), xmax)

    ux1 = upp_new - xval
    xl1 = xval - low_new
    ux2 = ux1 * ux1
    xl2 = xl1 * xl1

    df0dxp = np.maximum(df0dx, 0.0)
    df0dxm = np.maximum(-df0dx, 0.0)
    xmamiinv = 1.0 / xmami
    p0 = ux2 * (1.001 * df0dxp + 0.001 * df0dxm + raa0 * xmamiinv)
    q0 = xl2 * (0.001 * df0dxp + 1.001 * df0dxm + raa0 * xmamiinv)

    dfdxp = np.maximum(dfdx, 0.0)
    dfdxm = np.maximum(-dfdx, 0.0)
    P = (1.001 * dfdxp + 0.001 * dfdxm + raa0 * xmamiinv[None, :]) * ux2[None, :]
    Q = (0.001 * dfdxp + 1.001 * dfdxm + raa0 * xmamiinv[None, :]) * xl2[None, :]
    b = P @ (1.0 / ux1) + Q @ (1.0 / xl1) - fval

    xmma = _subsolv(m, n, epsimin, low_new, upp_new, alfa, beta, p0, q0, P, Q, a0, a, b, c, d)
    return xmma, low_new, upp_new
