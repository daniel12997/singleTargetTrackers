#ifndef STT_UTILS_COVARIANCE_INTERSECTION_HPP
#define STT_UTILS_COVARIANCE_INTERSECTION_HPP

// Covariance Intersection (spec:L823-840).
//
// Free function to fuse two Gaussian estimates without requiring knowledge of
// their cross-correlation. Minimizes trace(P_fused(omega)) over omega in [0, 1]
// using Brent's method (spec:L838).
//
// Result is conservative: P_fused(omega*) is guaranteed to be smaller (in
// positive-semidefinite sense) than both inputs for any actual correlation.
//
// References:
//   Julier, S. J. and Uhlmann, J. K. (1997). "A Non-divergent Estimation Algorithm in the Presence of Unknown Correlations." Proc. American Control Conference, 4, 2369-2373.
//   Reinhardt, M., Noack, B., and Hanebeck, U. D. (2012). "Closed-Form Optimization of Covariance Intersection for Low-Dimensional Matrices." Proc. FUSION.

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop
#include <cmath>
#include <limits>
#include <stdexcept>

namespace stt {

struct CIResult {
    arma::vec x;    // Fused state estimate
    arma::mat P;    // Fused covariance
    double omega;   // Optimal weight for first estimate (0 <= omega <= 1)
};

namespace ci_impl {

// Compute P_fused(omega) = [omega * P1^{-1} + (1-omega) * P2^{-1}]^{-1}
// and return its trace.
inline double computeTraceFused(const arma::vec& /*x1*/, const arma::mat& P1,
                                const arma::vec& /*x2*/, const arma::mat& P2,
                                double omega) {
    const double eps = 1e-12;
    if (omega < eps || omega > 1.0 - eps) {
        // Boundary: return trace of corresponding estimate
        if (omega < eps) {
            return arma::trace(P2);
        } else {
            return arma::trace(P1);
        }
    }

    arma::mat P1_inv, P2_inv;
    try {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
        P1_inv = arma::inv(P1);
        P2_inv = arma::inv(P2);
#pragma GCC diagnostic pop
    } catch (...) {
        return std::numeric_limits<double>::infinity();
    }

    arma::mat P_fused_inv = omega * P1_inv + (1.0 - omega) * P2_inv;
    arma::mat P_fused;
    try {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
        P_fused = arma::inv(P_fused_inv);
#pragma GCC diagnostic pop
    } catch (...) {
        return std::numeric_limits<double>::infinity();
    }

    return arma::trace(P_fused);
}

// Brent's minimization of trace(P_fused(omega)) over [0, 1]
// Implements Brent (1973) algorithm
inline double brentMinimize(const arma::vec& x1, const arma::mat& P1,
                            const arma::vec& x2, const arma::mat& P2,
                            double tol = 1e-8, int maxIter = 100) {
    // Bracket the minimum on [0, 1]
    double a = 0.0, b = 1.0;
    double fa = computeTraceFused(x1, P1, x2, P2, a);
    double fb = computeTraceFused(x1, P1, x2, P2, b);

    // Start with golden section search to bracket minimum
    double c = a + 0.381966 * (b - a);
    double fc = computeTraceFused(x1, P1, x2, P2, c);

    if (fc < fa && fc < fb) {
        // c is in between
        if (c - a < b - c) {
            b = c;
            fb = fc;
        } else {
            a = c;
            fa = fc;
        }
    } else if (fa < fb) {
        b = c;
        fb = fc;
    } else {
        a = c;
        fa = fc;
    }

    // Brent's method
    double x = a, w = a, v = a;
    double fx = fa, fw = fa, fv = fa;
    double d = 0.0, e = 0.0;

    for (int iter = 0; iter < maxIter; ++iter) {
        double xm = 0.5 * (a + b);
        double tol1 = tol * std::abs(x) + 1e-10;
        double tol2 = 2.0 * tol1;

        if (std::abs(x - xm) <= (tol2 - 0.5 * (b - a))) {
            return x;  // Converged
        }

        // Try parabolic fit
        bool doParabolic = false;
        double u = 0.0;

        if (std::abs(e) > tol1) {
            // Fit parabola through (w,fw), (x,fx), (v,fv)
            double r = (x - w) * (fx - fv);
            double q = (x - v) * (fx - fw);
            double p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if (q > 0.0) {
                p = -p;
            } else {
                q = -q;
            }

            if (std::abs(p) < std::abs(0.5 * q * e) && p > q * (a - x) && p < q * (b - x)) {
                // Accept parabolic step
                d = p / q;
                u = x + d;
                if ((u - a) < tol2 || (b - u) < tol2) {
                    d = (xm > x) ? tol1 : -tol1;
                }
                doParabolic = true;
            }
        }

        if (!doParabolic) {
            // Golden section step
            e = (x >= xm) ? (a - x) : (b - x);
            d = 0.381966 * e;
            u = x + d;
        }

        // Evaluate function at u
        double fu = computeTraceFused(x1, P1, x2, P2, u);

        // Update points
        if (fu <= fx) {
            if (u >= x) {
                a = x;
            } else {
                b = x;
            }
            v = w; fv = fw;
            w = x; fw = fx;
            x = u; fx = fu;
        } else {
            if (u < x) {
                a = u;
            } else {
                b = u;
            }
            if (fu <= fw || w == x) {
                v = w; fv = fw;
                w = u; fw = fu;
            } else if (fu <= fv || v == x || v == w) {
                v = u; fv = fu;
            }
        }
    }

    return x;  // Return best omega found
}

}  // namespace ci_impl

// Covariance intersection: fuse two estimates without cross-correlation knowledge
inline CIResult covarianceIntersection(const arma::vec& x1, const arma::mat& P1,
                                       const arma::vec& x2, const arma::mat& P2) {
    const arma::uword n = x1.n_rows;
    if (x2.n_rows != n || P1.n_rows != n || P1.n_cols != n ||
        P2.n_rows != n || P2.n_cols != n) {
        throw std::invalid_argument("CovarianceIntersection: dimension mismatch");
    }

    // Find optimal omega via Brent's minimization
    double omega = ci_impl::brentMinimize(x1, P1, x2, P2);

    // Compute fused covariance and state
    arma::mat P1_inv, P2_inv;
    try {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
        P1_inv = arma::inv(P1);
        P2_inv = arma::inv(P2);
#pragma GCC diagnostic pop
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("CovarianceIntersection: inversion failed: ") + e.what());
    }

    arma::mat P_fused_inv = omega * P1_inv + (1.0 - omega) * P2_inv;
    arma::mat P_fused;
    try {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
        P_fused = arma::inv(P_fused_inv);
#pragma GCC diagnostic pop
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("CovarianceIntersection: final inversion failed: ") + e.what());
    }

    // Fused state (using inverse-covariance form)
    arma::vec x_fused = P_fused * (omega * P1_inv * x1 + (1.0 - omega) * P2_inv * x2);

    CIResult result;
    result.x = x_fused;
    result.P = P_fused;
    result.omega = omega;
    return result;
}

}  // namespace stt

#endif  // STT_UTILS_COVARIANCE_INTERSECTION_HPP
