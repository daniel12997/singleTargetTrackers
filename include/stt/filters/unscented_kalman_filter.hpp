#ifndef STT_FILTERS_UNSCENTED_KALMAN_FILTER_HPP
#define STT_FILTERS_UNSCENTED_KALMAN_FILTER_HPP

// Unscented Kalman Filter (spec:L224-226).
//
// Scaled unscented transform with alpha, beta, kappa parameters.
// Additive noise: sigma points from state covariance only, Q added after predict.
// Angular components use circular averaging (spec:L726).
//
// References:
//   Julier & Uhlmann (1997) original UKF (spec:L1057)
//   Julier (2002) scaled UT (spec:L1058)
//   Wan & van der Merwe (2000) practical UKF (spec:L1060)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>
#include <cmath>

namespace stt {

template <typename MotionModel>
struct UKFParams : public MotionModel {
    double alpha = 1e-3;  // (spec:L134)
    double beta = 2.0;
    double kappa = 0.0;
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class UKF
    : public FilterBase<UKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

    using Base = FilterBase<UKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit UKF(const UKFParams<MotionModel>& params)
        : alpha_(params.alpha), beta_(params.beta), kappa_(params.kappa),
          enableSmoothing_(params.enableSmoothing) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

    // Override gate() to compute S from sigma points (no explicit H needed)
    template <typename Platform>
    double gate(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        const arma::uword n = Base::x_.n_rows;
        const arma::uword m = z.n_rows;
        auto isAngle = Base::measModel_.isAngularComponent();

        SigmaPoints sp = generateSigmaPoints(Base::x_, Base::P_);

        // Transform sigma points through h(x, platform)
        arma::mat Zi(m, 2 * n + 1);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            Zi.col(i) = Base::measModel_.template h<MotionModel>(sp.points.col(i), platform);
        }

        // Predicted measurement mean (circular averaging for angles)
        arma::vec z_pred = arma::zeros(m);
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                double S_sum = 0.0, C_sum = 0.0;
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    S_sum += sp.wm(i) * std::sin(Zi(j, i));
                    C_sum += sp.wm(i) * std::cos(Zi(j, i));
                }
                z_pred(j) = std::atan2(S_sum, C_sum);
            } else {
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    z_pred(j) += sp.wm(i) * Zi(j, i);
                }
            }
        }

        // Innovation covariance S from sigma points
        arma::mat S = arma::zeros(m, m);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            arma::vec dz = Zi.col(i) - z_pred;
            // Wrap angular residuals
            for (arma::uword j = 0; j < m; ++j) {
                if (j < isAngle.size() && isAngle[j]) {
                    dz(j) = AngleWrap<double>(Zi(j, i)) - AngleWrap<double>(z_pred(j));
                }
            }
            S += sp.wc(i) * dz * dz.t();
        }
        S += R;

        // Innovation with wrapping
        arma::vec innov = z - z_pred;
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                innov(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred(j));
            }
        }

        return arma::dot(innov, arma::solve(S, innov));
    }

private:
    double alpha_, beta_, kappa_;
    bool enableSmoothing_ = false;

    struct SigmaPoints {
        arma::mat points;     // n × (2n+1) — each column is a sigma point
        arma::vec wm;         // mean weights (2n+1)
        arma::vec wc;         // covariance weights (2n+1)
    };

    SigmaPoints generateSigmaPoints(const arma::vec& x, const arma::mat& P) const {
        const arma::uword n = x.n_rows;
        const double lambda = alpha_ * alpha_ * (static_cast<double>(n) + kappa_) - static_cast<double>(n);
        const double c = static_cast<double>(n) + lambda;

        SigmaPoints sp;
        sp.points.resize(n, 2 * n + 1);
        sp.wm.resize(2 * n + 1);
        sp.wc.resize(2 * n + 1);

        // Weights
        sp.wm(0) = lambda / c;
        sp.wc(0) = lambda / c + (1.0 - alpha_ * alpha_ + beta_);
        for (arma::uword i = 1; i <= 2 * n; ++i) {
            sp.wm(i) = 1.0 / (2.0 * c);
            sp.wc(i) = 1.0 / (2.0 * c);
        }

        // Cholesky of scaled covariance
        arma::mat L;
        bool ok = arma::chol(L, c * P, "lower");
        if (!ok) {
            throw std::runtime_error("UKF: Cholesky decomposition failed — covariance not positive definite");
        }

        sp.points.col(0) = x;
        for (arma::uword i = 0; i < n; ++i) {
            sp.points.col(i + 1) = x + L.col(i);
            sp.points.col(i + 1 + n) = x - L.col(i);
        }

        return sp;
    }

    template <typename Platform>
    void predictImpl(double dt, const Platform& platform) {
        predictImpl_IMM(dt, platform, typename is_imm<MotionModel>::type{});
    }

    // IMM predict: interact → predictSubModels (spec:L613-615)
    // combine() is NOT called here; it runs only after update() (spec:L623)
    template <typename Platform>
    void predictImpl_IMM(double dt, const Platform& /*platform*/, std::true_type) {
        Base::motionModel_.interact(Base::x_, Base::P_);
        Base::motionModel_.predictSubModels(dt);
        // Probability-weighted mean (not full combine — no spread-of-means)
        const arma::uword nModels = static_cast<arma::uword>(
            std::remove_reference<decltype(Base::motionModel_)>::type::kNumModels);
        Base::x_.zeros();
        Base::P_.zeros();
        for (arma::uword j = 0; j < nModels; ++j) {
            Base::x_ += Base::motionModel_.modelProbs(j) * Base::motionModel_.subModelStates[j];
            Base::P_ += Base::motionModel_.modelProbs(j) * Base::motionModel_.subModelCovs[j];
        }
        Base::enforceSymmetry(Base::P_);
    }

    // Non-IMM predict: dispatch on kIsAngleSpace
    template <typename Platform>
    void predictImpl_IMM(double dt, const Platform& platform, std::false_type) {
        predictImpl_AngleSpace(dt, platform,
            std::integral_constant<bool, state_traits<MotionModel>::kIsAngleSpace>{});
    }

    // AngleSpaceState predict: propagate sigma points through 3-arg f(x, dt, platform) (spec:L96)
    template <typename Platform>
    void predictImpl_AngleSpace(double dt, const Platform& platform, std::true_type) {
        Base::motionModel_.cacheState(Base::x_);

        const arma::uword n = Base::x_.n_rows;
        SigmaPoints sp = generateSigmaPoints(Base::x_, Base::P_);

        // Propagate sigma points through f(x, dt, platform)
        arma::mat Xi(n, 2 * n + 1);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            Xi.col(i) = Base::motionModel_.f(sp.points.col(i), dt, platform);
        }

        Base::x_ = Xi * sp.wm;

        Base::P_ = arma::zeros(n, n);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            arma::vec dx = Xi.col(i) - Base::x_;
            Base::P_ += sp.wc(i) * dx * dx.t();
        }
        Base::P_ += Base::motionModel_.Q(dt);
        Base::enforceSymmetry(Base::P_);
    }

    // Non-AngleSpace (Cartesian) predict: standard UKF unscented transform
    template <typename Platform>
    void predictImpl_AngleSpace(double dt, const Platform& /*platform*/, std::false_type) {
        // Store pre-predict state for smoothing
        arma::vec x_filtered_prev = Base::x_;
        arma::mat P_filtered_prev = Base::P_;

        // Cache pre-predict state for state-dependent Q (frozen-coefficient, spec:L552)
        Base::motionModel_.cacheState(Base::x_);

        const arma::uword n = Base::x_.n_rows;
        // Generate sigma points from current (pre-predict) state
        SigmaPoints sp = generateSigmaPoints(Base::x_, Base::P_);

        // Propagate sigma points through f(x, dt)
        arma::mat Xi(n, 2 * n + 1);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            Xi.col(i) = Base::motionModel_.f(sp.points.col(i), dt);
        }

        // Weighted mean
        Base::x_ = Xi * sp.wm;

        // Weighted covariance + Q (additive noise, spec:L226)
        Base::P_ = arma::zeros(n, n);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            arma::vec dx = Xi.col(i) - Base::x_;
            Base::P_ += sp.wc(i) * dx * dx.t();
        }
        // Add process noise (Q evaluated at pre-predict state)
        Base::P_ += Base::motionModel_.Q(dt);
        Base::enforceSymmetry(Base::P_);

        // Store track point for smoothing with cross-covariance
        if (enableSmoothing_) {
            // Compute cross-covariance between pre-predict state and predicted sigma points
            arma::mat P_cross = arma::zeros(n, n);
            for (arma::uword i = 0; i <= 2 * n; ++i) {
                arma::vec dx = sp.points.col(i) - x_filtered_prev;
                arma::vec dxi = Xi.col(i) - Base::x_;
                P_cross += sp.wc(i) * dx * dxi.t();
            }
            TrackPoint pt;
            pt.timestamp = 0.0;
            pt.x_filtered = x_filtered_prev;
            pt.P_filtered = P_filtered_prev;
            pt.x_predicted = Base::x_;
            pt.P_predicted = Base::P_;
            pt.P_cross = P_cross;
            pt.hasCrossCovariance = true;
            this->history_.push_back(pt);
        }
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        updateImpl_IMM(z, R, platform, typename is_imm<MotionModel>::type{});
    }

    // IMM update: updateSubModels → updateModelProbs → combine (spec:L617-621)
    template <typename Platform>
    void updateImpl_IMM(const arma::vec& z, const arma::mat& R,
                        const Platform& platform, std::true_type) {
        Base::motionModel_.updateSubModels(z, R, Base::measModel_, platform);
        Base::motionModel_.updateModelProbs();
        Base::motionModel_.combine(Base::x_, Base::P_);
        Base::enforceSymmetry(Base::P_);

        // Probability-weighted combined innovation for diagnostics
        const arma::uword kNumModels = static_cast<arma::uword>(
            std::remove_reference<decltype(Base::motionModel_)>::type::kNumModels);
        arma::vec probs = Base::motionModel_.getModelProbabilities();
        Base::innovation_.zeros(z.n_rows);
        for (arma::uword j = 0; j < kNumModels; ++j) {
            Base::innovation_ += probs(j) * Base::motionModel_.subModelInnovations[j];
        }
        Base::S_ = Base::motionModel_.subModelInnovationCovs[0];
    }

    // Cache platform in motion model for AngleSpace models (spec:L96)
    template <typename Platform>
    void cachePlatformIfAngleSpace(const Platform& platform, std::true_type) {
        Base::motionModel_.cachePlatform(platform);
    }

    // No-op for non-AngleSpace models
    template <typename Platform>
    void cachePlatformIfAngleSpace(const Platform& /*platform*/, std::false_type) {}

    // Non-IMM update: standard UKF unscented transform
    template <typename Platform>
    void updateImpl_IMM(const arma::vec& z, const arma::mat& R,
                        const Platform& platform, std::false_type) {
        // For AngleSpaceState models, cache the platform so predict(dt) can use it
        cachePlatformIfAngleSpace(platform,
            std::integral_constant<bool, state_traits<MotionModel>::kIsAngleSpace>{});

        const arma::uword n = Base::x_.n_rows;
        const arma::uword m = z.n_rows;
        auto isAngle = Base::measModel_.isAngularComponent();

        SigmaPoints sp = generateSigmaPoints(Base::x_, Base::P_);

        // Transform sigma points through h(x, platform)
        // MotionModel passed as template arg to measurement model
        arma::mat Zi(m, 2 * n + 1);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            Zi.col(i) = Base::measModel_.template h<MotionModel>(sp.points.col(i), platform);
        }

        // Predicted measurement mean (circular averaging for angles, spec:L726)
        arma::vec z_pred = arma::zeros(m);
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                // Circular mean for angular components
                double S_sum = 0.0, C_sum = 0.0;
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    S_sum += sp.wm(i) * std::sin(Zi(j, i));
                    C_sum += sp.wm(i) * std::cos(Zi(j, i));
                }
                z_pred(j) = std::atan2(S_sum, C_sum);
            } else {
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    z_pred(j) += sp.wm(i) * Zi(j, i);
                }
            }
        }

        // Innovation covariance S and cross-covariance P_xz
        arma::mat S = arma::zeros(m, m);
        arma::mat P_xz = arma::zeros(n, m);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            arma::vec dz = Zi.col(i) - z_pred;
            // Wrap angular residuals (spec:L726)
            for (arma::uword j = 0; j < m; ++j) {
                if (j < isAngle.size() && isAngle[j]) {
                    dz(j) = AngleWrap<double>(Zi(j, i)) - AngleWrap<double>(z_pred(j));
                }
            }
            arma::vec dx = sp.points.col(i) - Base::x_;
            S += sp.wc(i) * dz * dz.t();
            P_xz += sp.wc(i) * dx * dz.t();
        }
        S += R;

        // Kalman gain
        arma::mat K = arma::solve(S, P_xz.t()).t();  // spec:L807 — use solve, not inv

        // Innovation with wrapping
        Base::innovation_ = z - z_pred;
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                Base::innovation_(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred(j));
            }
        }
        Base::S_ = S;

        // State and covariance update (spec:L805)
        arma::vec x_updated = Base::x_;
        arma::mat P_updated = Base::P_;
        Base::x_ += K * Base::innovation_;
        Base::P_ -= K * S * K.t();
        Base::enforceSymmetry(Base::P_);

        // Update last stored track point with filtered estimate
        if (enableSmoothing_ && !this->history_.empty()) {
            this->history_.points.back().x_filtered = Base::x_;
            this->history_.points.back().P_filtered = Base::P_;
        }
    }
};

}  // namespace stt

#endif  // STT_FILTERS_UNSCENTED_KALMAN_FILTER_HPP
