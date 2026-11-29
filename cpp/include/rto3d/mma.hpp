#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace rto3d {

// Exact Krister Svanberg (2007/2008) MMA for single-constraint (m=1) topology optimization
inline void mmasub_m1(
    int n,
    int iter_num,
    const std::vector<double>& xval,
    const std::vector<double>& xmin,
    const std::vector<double>& xmax,
    const std::vector<double>& xold1,
    const std::vector<double>& xold2,
    double /*f0val*/,
    const std::vector<double>& df0dx,
    double fval,
    const std::vector<double>& dfdx,
    std::vector<double>& low,
    std::vector<double>& upp,
    std::vector<double>& xmma,
    double c_mma = 1000.0,
    double move = 0.5) {
    const double epsimin = 1e-7;
    const double raa0 = 1e-5;
    const double albefa = 0.1;
    const double asyinit = 0.5;
    const double asyincr = 1.2;
    const double asydecr = 0.7;
    const double a0 = 1.0, a = 0.0, d_mma = 0.0;

    std::vector<double> xmami(n), low_new(n), upp_new(n), alfa(n), beta(n);
    std::vector<double> p0(n), q0(n), P(n), Q(n);

    double b_rhs = -fval;
    for (int j = 0; j < n; ++j) {
        double xm = std::max(xmax[j] - xmin[j], 1e-5);
        xmami[j] = xm;
        if (iter_num < 3) {
            low_new[j] = xval[j] - asyinit * xm;
            upp_new[j] = xval[j] + asyinit * xm;
        } else {
            double zzz = (xval[j] - xold1[j]) * (xold1[j] - xold2[j]);
            double fac = (zzz > 0.0) ? asyincr : ((zzz < 0.0) ? asydecr : 1.0);
            double ln = xval[j] - fac * (xold1[j] - low[j]);
            double un = xval[j] + fac * (upp[j] - xold1[j]);
            low_new[j] = std::clamp(ln, xval[j] - 10.0 * xm, xval[j] - 0.01 * xm);
            upp_new[j] = std::clamp(un, xval[j] + 0.01 * xm, xval[j] + 10.0 * xm);
        }

        double a1 = low_new[j] + albefa * (xval[j] - low_new[j]);
        double a2 = xval[j] - move * (xmax[j] - xmin[j]);
        alfa[j] = std::max(std::max(a1, a2), xmin[j]);

        double b1 = upp_new[j] - albefa * (upp_new[j] - xval[j]);
        double b2 = xval[j] + move * (xmax[j] - xmin[j]);
        beta[j] = std::min(std::min(b1, b2), xmax[j]);

        double ux1 = upp_new[j] - xval[j];
        double xl1 = xval[j] - low_new[j];
        double ux2 = ux1 * ux1;
        double xl2 = xl1 * xl1;
        double xminv = 1.0 / xm;

        double df0p = std::max(df0dx[j], 0.0);
        double df0m = std::max(-df0dx[j], 0.0);
        p0[j] = ux2 * (1.001 * df0p + 0.001 * df0m + raa0 * xminv);
        q0[j] = xl2 * (0.001 * df0p + 1.001 * df0m + raa0 * xminv);

        double dfp = std::max(dfdx[j], 0.0);
        double dfm = std::max(-dfdx[j], 0.0);
        P[j] = ux2 * (1.001 * dfp + 0.001 * dfm + raa0 * xminv);
        Q[j] = xl2 * (0.001 * dfp + 1.001 * dfm + raa0 * xminv);
        b_rhs += P[j] / ux1 + Q[j] / xl1;
    }

    // Primal-dual interior-point subsolv (m = 1)
    double epsi = 1.0;
    std::vector<double> x(n), xsi(n), eta(n);
    for (int j = 0; j < n; ++j) {
        x[j] = 0.5 * (alfa[j] + beta[j]);
        xsi[j] = std::max(1.0, 1.0 / std::max(x[j] - alfa[j], 1e-12));
        eta[j] = std::max(1.0, 1.0 / std::max(beta[j] - x[j], 1e-12));
    }
    double y = 1.0, z = 1.0, lam = 1.0;
    double mu = std::max(1.0, 0.5 * c_mma), zet = 1.0, s = 1.0;

    std::vector<double> dx(n), dxsi(n), deta(n), xold(n), xsiold(n), etaold(n);
    std::vector<double> delx(n), diagxinv(n), GG(n);

    auto eval_residual = [&](double& rnorm, double& rmax) {
        double gvec = 0.0;
        double sum2 = 0.0;
        rmax = 0.0;
        for (int j = 0; j < n; ++j) {
            double ux1 = upp_new[j] - x[j];
            double xl1 = x[j] - low_new[j];
            double plam = p0[j] + P[j] * lam;
            double qlam = q0[j] + Q[j] * lam;
            gvec += P[j] / ux1 + Q[j] / xl1;
            double dpsidx = plam / (ux1 * ux1) - qlam / (xl1 * xl1);
            double rx = dpsidx - xsi[j] + eta[j];
            double rxs = xsi[j] * (x[j] - alfa[j]) - epsi;
            double ret = eta[j] * (beta[j] - x[j]) - epsi;
            sum2 += rx * rx + rxs * rxs + ret * ret;
            rmax = std::max(rmax, std::max(std::abs(rx), std::max(std::abs(rxs), std::abs(ret))));
        }
        double ry = c_mma + d_mma * y - mu - lam;
        double rz = a0 - zet - a * lam;
        double rl = gvec - a * z - y + s - b_rhs;
        double rmu = mu * y - epsi;
        double rzet = zet * z - epsi;
        double rs = lam * s - epsi;
        sum2 += ry * ry + rz * rz + rl * rl + rmu * rmu + rzet * rzet + rs * rs;
        rmax = std::max(rmax, std::max(std::max(std::abs(ry), std::abs(rz)),
               std::max(std::max(std::abs(rl), std::abs(rmu)), std::max(std::abs(rzet), std::abs(rs)))));
        rnorm = std::sqrt(sum2);
    };

    while (epsi > epsimin) {
        double residunorm = 0.0, residumax = 0.0;
        eval_residual(residunorm, residumax);

        int ittt = 0;
        while (residumax > 0.9 * epsi && ittt < 200) {
            ++ittt;
            double gvec = 0.0;
            double gg_diagxinv_gg = 0.0;
            double gg_delx_diagxinv = 0.0;

            for (int j = 0; j < n; ++j) {
                double ux1 = upp_new[j] - x[j];
                double xl1 = x[j] - low_new[j];
                double ux2 = ux1 * ux1, xl2 = xl1 * xl1;
                double ux3 = ux1 * ux2, xl3 = xl1 * xl2;
                double plam = p0[j] + P[j] * lam;
                double qlam = q0[j] + Q[j] * lam;
                gvec += P[j] / ux1 + Q[j] / xl1;
                double ggj = P[j] / ux2 - Q[j] / xl2;
                GG[j] = ggj;
                double dpsidx = plam / ux2 - qlam / xl2;
                double dxj = dpsidx - epsi / (x[j] - alfa[j]) + epsi / (beta[j] - x[j]);
                delx[j] = dxj;
                double dgx = 2.0 * (plam / ux3 + qlam / xl3) + xsi[j] / (x[j] - alfa[j]) + eta[j] / (beta[j] - x[j]);
                double invd = 1.0 / dgx;
                diagxinv[j] = invd;
                gg_diagxinv_gg += ggj * ggj * invd;
                gg_delx_diagxinv += ggj * dxj * invd;
            }

            double dely = c_mma + d_mma * y - lam - epsi / y;
            double delz = a0 - a * lam - epsi / z;
            double dellam = gvec - a * z - y - b_rhs + epsi / lam;
            double diagy = d_mma + mu / y;
            double diaglamyi = s / lam + 1.0 / diagy;

            // Solve 2x2 system: [Alam, a; a, -zet/z] [dlam; dz] = [blam; delz]
            double Alam = diaglamyi + gg_diagxinv_gg;
            double blam = dellam + dely / diagy - gg_delx_diagxinv;
            double A22 = -zet / z;
            double det2 = Alam * A22 - a * a;
            double dlam = (A22 * blam - a * delz) / det2;
            double dz   = (-a * blam + Alam * delz) / det2;

            double dy = (-dely + dlam) / diagy;
            double dmu = -mu + epsi / y - (mu * dy) / y;
            double dzet = -zet + epsi / z - (zet * dz) / z;
            double ds = -s + epsi / lam - (s * dlam) / lam;

            double stmxx = std::max(
                std::max(-1.01 * dy / y, -1.01 * dz / z),
                std::max(std::max(-1.01 * dlam / lam, -1.01 * dmu / mu),
                         std::max(-1.01 * dzet / zet, -1.01 * ds / s))
            );
            double stmalbe = 0.0;
            for (int j = 0; j < n; ++j) {
                double dxj = -(delx[j] + GG[j] * dlam) * diagxinv[j];
                dx[j] = dxj;
                double dxsj = -xsi[j] + epsi / (x[j] - alfa[j]) - (xsi[j] * dxj) / (x[j] - alfa[j]);
                double detj = -eta[j] + epsi / (beta[j] - x[j]) + (eta[j] * dxj) / (beta[j] - x[j]);
                dxsi[j] = dxsj;
                deta[j] = detj;
                stmxx = std::max(stmxx, std::max(-1.01 * dxsj / xsi[j], -1.01 * detj / eta[j]));
                stmalbe = std::max(stmalbe, std::max(-1.01 * dxj / (x[j] - alfa[j]),
                                                      1.01 * dxj / (beta[j] - x[j])));
            }
            double steg = 1.0 / std::max(1.0, std::max(stmalbe, stmxx));

            xold = x; xsiold = xsi; etaold = eta;
            double yold = y, zold = z, lamold = lam, muold = mu, zetold = zet, sold = s;

            int itto = 0;
            double resinew = 2.0 * residunorm;
            while (resinew > residunorm && itto < 50) {
                ++itto;
                for (int j = 0; j < n; ++j) {
                    x[j] = xold[j] + steg * dx[j];
                    xsi[j] = xsiold[j] + steg * dxsi[j];
                    eta[j] = etaold[j] + steg * deta[j];
                }
                y = yold + steg * dy;
                z = zold + steg * dz;
                lam = lamold + steg * dlam;
                mu = muold + steg * dmu;
                zet = zetold + steg * dzet;
                s = sold + steg * ds;
                eval_residual(resinew, residumax);
                steg *= 0.5;
            }
            residunorm = resinew;
        }
        if (ittt > 198) break;
        epsi *= 0.1;
    }

    low.swap(low_new);
    upp.swap(upp_new);
    xmma.swap(x);
}

}  // namespace rto3d
