#pragma once

#include <cmath>

namespace rto3d {

inline void heaviside_gamma_derivs(double x, double c, double beta,
                                   double& s, double& s1, double& s2, double& s3) {
    const double z = beta * (x - c);
    if (z >= 0.0) {
        const double ez = std::exp(-z);
        s = 1.0 / (1.0 + ez);
    } else {
        const double ez = std::exp(z);
        s = ez / (1.0 + ez);
    }
    const double om = 1.0 - s;
    s1 = beta * s * om;
    s2 = beta * beta * s * om * (1.0 - 2.0 * s);
    s3 = beta * beta * beta * s * om * (1.0 - 6.0 * s + 6.0 * s * s);
}

inline double pow_d0(double x, double p) {
    if (p == 0.0) return 1.0;
    if (x <= 0.0) return 0.0;
    return std::pow(x, p);
}

inline double pow_d1(double x, double p) {
    if (p == 0.0) return 0.0;
    if (p == 1.0) return 1.0;
    if (x <= 0.0) return 0.0;
    return p * std::pow(x, p - 1.0);
}

inline double pow_d2(double x, double p) {
    if (p == 0.0 || p == 1.0) return 0.0;
    if (p == 2.0) return 2.0;
    if (x <= 0.0) return 0.0;
    return p * (p - 1.0) * std::pow(x, p - 2.0);
}

inline double pow_d3(double x, double p) {
    if (p == 0.0 || p == 1.0 || p == 2.0) return 0.0;
    if (p == 3.0) return 6.0;
    if (x <= 0.0) return 0.0;
    return p * (p - 1.0) * (p - 2.0) * std::pow(x, p - 3.0);
}

inline double det3_and_inv(const double Fv[9], double Fi[3][3]) {
    const double f00 = Fv[0], f10 = Fv[1], f20 = Fv[2];
    const double f01 = Fv[3], f11 = Fv[4], f21 = Fv[5];
    const double f02 = Fv[6], f12 = Fv[7], f22 = Fv[8];

    const double c00 = f11 * f22 - f12 * f21;
    const double c01 = -(f10 * f22 - f12 * f20);
    const double c02 = f10 * f21 - f11 * f20;

    const double det = f00 * c00 + f01 * c01 + f02 * c02;
    const double invJ = 1.0 / det;

    Fi[0][0] = c00 * invJ;
    Fi[1][0] = c01 * invJ;
    Fi[2][0] = c02 * invJ;
    Fi[0][1] = -(f01 * f22 - f02 * f21) * invJ;
    Fi[1][1] =  (f00 * f22 - f02 * f20) * invJ;
    Fi[2][1] = -(f00 * f21 - f01 * f20) * invJ;
    Fi[0][2] =  (f01 * f12 - f02 * f11) * invJ;
    Fi[1][2] = -(f00 * f12 - f02 * f10) * invJ;
    Fi[2][2] =  (f00 * f11 - f01 * f10) * invJ;
    return det;
}

inline void mat3_mul_vec9(const double A[3][3], const double Bv[9], double C[3][3]) {
    for (int i = 0; i < 3; ++i) {
        const double a0 = A[i][0], a1 = A[i][1], a2 = A[i][2];
        C[i][0] = a0 * Bv[0] + a1 * Bv[1] + a2 * Bv[2];
        C[i][1] = a0 * Bv[3] + a1 * Bv[4] + a2 * Bv[5];
        C[i][2] = a0 * Bv[6] + a1 * Bv[7] + a2 * Bv[8];
    }
}

inline void mat3_mul(const double A[3][3], const double B[3][3], double C[3][3]) {
    for (int i = 0; i < 3; ++i) {
        const double a0 = A[i][0], a1 = A[i][1], a2 = A[i][2];
        for (int j = 0; j < 3; ++j) {
            C[i][j] = a0 * B[0][j] + a1 * B[1][j] + a2 * B[2][j];
        }
    }
}

inline void mat3_mul_transpose_to_vec9(const double A[3][3], const double B[3][3], double sign, double out[9]) {
    for (int j = 0; j < 3; ++j) {
        const double b0 = B[j][0], b1 = B[j][1], b2 = B[j][2];
        for (int i = 0; i < 3; ++i) {
            out[i + 3 * j] = sign * (A[i][0] * b0 + A[i][1] * b1 + A[i][2] * b2);
        }
    }
}

inline double neo_hookean_P_A4_3d(const double Fv[9], double E, double nu,
                                  double P[9], double A4[9][9]) {
    const double mu = E / (2.0 * (1.0 + nu));
    const double kb = E / (3.0 * (1.0 - 2.0 * nu));

    double Fi[3][3];
    const double J = det3_and_inv(Fv, Fi);
    double I1 = 0.0;
    for (int a = 0; a < 9; ++a) I1 += Fv[a] * Fv[a];

    const double Jm23 = std::pow(J, -2.0 / 3.0);
    const double c0 = mu * Jm23;
    const double psi = 0.5 * kb * (J - 1.0) * (J - 1.0) + 0.5 * (c0 * I1 - 3.0 * mu);

    const double alpha1 = kb * (J * J - J) - (1.0 / 3.0) * c0 * I1;
    const double alpha2 = kb * (2.0 * J * J - J) + (2.0 / 9.0) * c0 * I1;
    const double alpha3 = -(2.0 / 3.0) * c0;

    double Fitv[9];
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            const int a = i + 3 * j;
            const double fit = Fi[j][i];
            Fitv[a] = fit;
            P[a] = alpha1 * fit + c0 * Fv[a];
        }
    }

    for (int a = 0; a < 9; ++a) {
        const int i = a % 3, j = a / 3;
        const double fa = Fv[a], fita = Fitv[a];
        for (int b = 0; b < 9; ++b) {
            const int k = b % 3, l = b / 3;
            double val = -alpha1 * Fi[j][k] * Fi[l][i]
                         + alpha2 * fita * Fitv[b]
                         + alpha3 * (fita * Fv[b] + fa * Fitv[b]);
            if (a == b) val += c0;
            A4[a][b] = val;
        }
    }
    return psi;
}

inline void contract_A6_3d(const double Fv[9], double E, double nu,
                           const double Uv[9], const double Vv[9], double out[9]) {
    const double mu = E / (2.0 * (1.0 + nu));
    const double kb = E / (3.0 * (1.0 - 2.0 * nu));

    double Fi[3][3];
    const double J = det3_and_inv(Fv, Fi);
    double I1 = 0.0, sU = 0.0, sV = 0.0, wUV = 0.0;
    for (int a = 0; a < 9; ++a) {
        const double fa = Fv[a], ua = Uv[a], va = Vv[a];
        I1 += fa * fa;
        sU += fa * ua;
        sV += fa * va;
        wUV += ua * va;
    }

    const double c0 = mu * std::pow(J, -2.0 / 3.0);
    const double g1 = kb * (J * J - J) - (1.0 / 3.0) * c0 * I1;
    const double g2 = kb * (2.0 * J * J - J) + (2.0 / 9.0) * c0 * I1;
    const double g3 = kb * (4.0 * J * J - J) - (4.0 / 27.0) * c0 * I1;
    const double h1 = -(2.0 / 3.0) * c0;
    const double h2 =  (4.0 / 9.0) * c0;

    double AU[3][3], AV[3][3];
    mat3_mul_vec9(Fi, Uv, AU);
    mat3_mul_vec9(Fi, Vv, AV);
    const double tU = AU[0][0] + AU[1][1] + AU[2][2];
    const double tV = AV[0][0] + AV[1][1] + AV[2][2];

    double qUV = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
            qUV += AU[i][k] * AV[k][i];

    const double da1_U = g2 * tU + h1 * sU;
    const double da1_V = g2 * tV + h1 * sV;
    const double d2a1_UV = g3 * tU * tV - g2 * qUV + h2 * (tU * sV + tV * sU) + h1 * wUV;

    const double dc0_U = h1 * tU;
    const double dc0_V = h1 * tV;
    const double d2c0_UV = h2 * tU * tV - h1 * qUV;

    double Fit[3][3], Fitv[9];
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i) {
            Fit[i][j] = Fi[j][i];
            Fitv[i + 3 * j] = Fi[j][i];
        }

    double M1U[9], M1V[9], AUAV[3][3], AVAU[3][3], S2[3][3], M2UV[9];
    mat3_mul_transpose_to_vec9(Fit, AU, -1.0, M1U);
    mat3_mul_transpose_to_vec9(Fit, AV, -1.0, M1V);
    mat3_mul(AU, AV, AUAV);
    mat3_mul(AV, AU, AVAU);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            S2[i][j] = AUAV[i][j] + AVAU[i][j];
    mat3_mul_transpose_to_vec9(Fit, S2, 1.0, M2UV);

    for (int a = 0; a < 9; ++a) {
        out[a] = d2a1_UV * Fitv[a] + da1_U * M1V[a] + da1_V * M1U[a]
               + g1 * M2UV[a] + d2c0_UV * Fv[a] + dc0_U * Vv[a] + dc0_V * Uv[a];
    }
}

inline void contract_A8_3d(const double Fv[9], double E, double nu,
                           const double Uv[9], const double Vv[9], const double Wv[9],
                           double out[9]) {
    const double mu = E / (2.0 * (1.0 + nu));
    const double kb = E / (3.0 * (1.0 - 2.0 * nu));

    double Fi[3][3];
    const double J = det3_and_inv(Fv, Fi);
    double I1 = 0.0, sU = 0.0, sV = 0.0, sW = 0.0, wUV = 0.0, wUW = 0.0, wVW = 0.0;
    for (int a = 0; a < 9; ++a) {
        const double fa = Fv[a], ua = Uv[a], va = Vv[a], wa = Wv[a];
        I1 += fa * fa;
        sU += fa * ua; sV += fa * va; sW += fa * wa;
        wUV += ua * va; wUW += ua * wa; wVW += va * wa;
    }

    const double c0 = mu * std::pow(J, -2.0 / 3.0);
    const double g1 = kb * (J * J - J) - (1.0 / 3.0) * c0 * I1;
    const double g2 = kb * (2.0 * J * J - J) + (2.0 / 9.0) * c0 * I1;
    const double g3 = kb * (4.0 * J * J - J) - (4.0 / 27.0) * c0 * I1;
    const double g4 = kb * (8.0 * J * J - J) + (8.0 / 81.0) * c0 * I1;
    const double h1 = -(2.0 / 3.0) * c0;
    const double h2 =  (4.0 / 9.0) * c0;
    const double h3 = -(8.0 / 27.0) * c0;

    double AU[3][3], AV[3][3], AW[3][3];
    mat3_mul_vec9(Fi, Uv, AU);
    mat3_mul_vec9(Fi, Vv, AV);
    mat3_mul_vec9(Fi, Wv, AW);

    const double tU = AU[0][0] + AU[1][1] + AU[2][2];
    const double tV = AV[0][0] + AV[1][1] + AV[2][2];
    const double tW = AW[0][0] + AW[1][1] + AW[2][2];

    double UV[3][3], VU[3][3], UW[3][3], WU[3][3], VW[3][3], WV[3][3];
    mat3_mul(AU, AV, UV); mat3_mul(AV, AU, VU);
    mat3_mul(AU, AW, UW); mat3_mul(AW, AU, WU);
    mat3_mul(AV, AW, VW); mat3_mul(AW, AV, WV);

    const double qUV = UV[0][0] + UV[1][1] + UV[2][2];
    const double qUW = UW[0][0] + UW[1][1] + UW[2][2];
    const double qVW = VW[0][0] + VW[1][1] + VW[2][2];

    double S_UV[3][3], S_UW[3][3], S_VW[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            S_UV[i][j] = UV[i][j] + VU[i][j];
            S_UW[i][j] = UW[i][j] + WU[i][j];
            S_VW[i][j] = VW[i][j] + WV[i][j];
        }

    double rUVW = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
            rUVW += S_UV[i][k] * AW[k][i];

    double P1[3][3], P2[3][3], P3[3][3], S3[3][3];
    mat3_mul(S_UV, AW, P1);
    mat3_mul(S_UW, AV, P2);
    mat3_mul(S_VW, AU, P3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            S3[i][j] = P1[i][j] + P2[i][j] + P3[i][j];

    const double da1_U = g2 * tU + h1 * sU;
    const double da1_V = g2 * tV + h1 * sV;
    const double da1_W = g2 * tW + h1 * sW;

    const double d2a1_UV = g3 * tU * tV - g2 * qUV + h2 * (tU * sV + tV * sU) + h1 * wUV;
    const double d2a1_UW = g3 * tU * tW - g2 * qUW + h2 * (tU * sW + tW * sU) + h1 * wUW;
    const double d2a1_VW = g3 * tV * tW - g2 * qVW + h2 * (tV * sW + tW * sV) + h1 * wVW;

    const double d3a1 =
        g4 * tU * tV * tW
        - g3 * (qUV * tW + qUW * tV + qVW * tU)
        + g2 * rUVW
        + h3 * (sU * tV * tW + sV * tU * tW + sW * tU * tV)
        + h2 * (wUV * tW + wUW * tV + wVW * tU - qUV * sW - qUW * sV - qVW * sU);

    const double d2c0_UV = h2 * tU * tV - h1 * qUV;
    const double d2c0_UW = h2 * tU * tW - h1 * qUW;
    const double d2c0_VW = h2 * tV * tW - h1 * qVW;

    const double d3c0 =
        h3 * tU * tV * tW
        - h2 * (qUV * tW + qUW * tV + qVW * tU)
        + h1 * rUVW;

    double Fit[3][3], Fitv[9];
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i) {
            Fit[i][j] = Fi[j][i];
            Fitv[i + 3 * j] = Fi[j][i];
        }

    double M1U[9], M1V[9], M1W[9], M2UV[9], M2UW[9], M2VW[9], M3[9];
    mat3_mul_transpose_to_vec9(Fit, AU, -1.0, M1U);
    mat3_mul_transpose_to_vec9(Fit, AV, -1.0, M1V);
    mat3_mul_transpose_to_vec9(Fit, AW, -1.0, M1W);
    mat3_mul_transpose_to_vec9(Fit, S_UV, 1.0, M2UV);
    mat3_mul_transpose_to_vec9(Fit, S_UW, 1.0, M2UW);
    mat3_mul_transpose_to_vec9(Fit, S_VW, 1.0, M2VW);
    mat3_mul_transpose_to_vec9(Fit, S3, -1.0, M3);

    for (int a = 0; a < 9; ++a) {
        out[a] = d3a1 * Fitv[a]
               + d2a1_UV * M1W[a] + d2a1_UW * M1V[a] + d2a1_VW * M1U[a]
               + da1_U * M2VW[a] + da1_V * M2UW[a] + da1_W * M2UV[a]
               + g1 * M3[a]
               + d3c0 * Fv[a]
               + d2c0_UV * Wv[a] + d2c0_UW * Vv[a] + d2c0_VW * Uv[a];
    }
}

}  // namespace rto3d
