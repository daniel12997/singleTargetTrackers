#ifndef STT_BENCHMARK_METRICS_HPP
#define STT_BENCHMARK_METRICS_HPP

// Benchmarking metrics for tracker evaluation.
//
// Implements RMSE, NEES, ANEES, track loss rate, and PCRLB (spec:L875-898).
//
// PCRLB (Posterior Cramer-Rao Lower Bound) computed via recursive covariance-form
// from Tichavsky, P., Muravchik, C. H., and Nehorai, A. (1998). "Posterior Cramer-Rao Bounds for Discrete-Time Nonlinear Filtering." IEEE Trans. Signal Processing, 46(5), 1386-1396. (spec:L888-893).

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"

#include <armadillo>
#include <vector>
#include <string>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <fstream>

namespace stt {

// Result structure for a single trial
struct TrialMetrics {
    std::vector<double> rmse_pos;      // position RMSE at each time step
    std::vector<double> rmse_vel;      // velocity RMSE at each time step
    std::vector<double> nees;          // NEES at each time step
    std::vector<double> pcrlb_pos;     // PCRLB lower bound on position error
    std::vector<double> pcrlb_vel;     // PCRLB lower bound on velocity error
    bool track_lost = false;           // whether track was lost (error > threshold)
    double peak_error = 0.0;           // maximum position error during trial
    size_t num_steps = 0;              // number of time steps in trial
};

// Aggregated results across multiple trials
struct BenchmarkResults {
    // Mean metrics
    std::vector<double> mean_rmse_pos;
    std::vector<double> mean_rmse_vel;
    std::vector<double> mean_nees;
    std::vector<double> mean_pcrlb_pos;
    std::vector<double> mean_pcrlb_vel;

    // Standard deviations
    std::vector<double> std_rmse_pos;
    std::vector<double> std_rmse_vel;
    std::vector<double> std_nees;

    // Aggregate statistics
    double overall_rmse_pos = 0.0;     // mean of all position RMSEs
    double overall_rmse_vel = 0.0;     // mean of all velocity RMSEs
    double overall_nees = 0.0;         // mean of all NEES values
    double anees = 0.0;                // average NEES with chi-squared bounds
    double track_loss_rate = 0.0;      // percentage of trials with track loss
    double mean_peak_error = 0.0;      // mean peak error across trials

    // Chi-squared bounds for ANEES (lower/upper)
    double anees_lower_bound = 0.0;
    double anees_upper_bound = 0.0;

    // Maneuvering-specific metrics
    double rmse_pos_steady = 0.0;           // steady-state RMSE (non-maneuvering phases)
    double rmse_pos_maneuver = 0.0;         // maneuver RMSE
    double peak_error_maneuver = 0.0;       // peak error during maneuver transient
    double maneuver_recovery_time = 0.0;    // time to return to steady-state
    double anees_steady = 0.0;              // steady-state ANEES
    double anees_maneuver = 0.0;            // maneuver ANEES

    size_t num_trials = 0;
    size_t num_steps = 0;

    // Write results to Markdown table
    std::string toMarkdown() const {
        std::ostringstream oss;
        oss << "# Benchmark Results\n\n";
        oss << "## Summary Statistics\n\n";
        oss << "| Metric | Value |\n";
        oss << "|--------|-------|\n";
        oss << "| Trials | " << num_trials << " |\n";
        oss << "| Steps | " << num_steps << " |\n";
        oss << "| Overall RMSE (pos) | " << std::fixed << std::setprecision(6)
            << overall_rmse_pos << " |\n";
        oss << "| Overall RMSE (vel) | " << std::fixed << std::setprecision(6)
            << overall_rmse_vel << " |\n";
        oss << "| Overall NEES | " << std::fixed << std::setprecision(6)
            << overall_nees << " |\n";
        oss << "| ANEES | " << std::fixed << std::setprecision(6) << anees
            << " [" << anees_lower_bound << ", " << anees_upper_bound << "] |\n";
        oss << "| Track Loss Rate | " << std::fixed << std::setprecision(2)
            << (track_loss_rate * 100.0) << "% |\n";
        oss << "| Mean Peak Error | " << std::fixed << std::setprecision(6)
            << mean_peak_error << " |\n";
        oss << "\n";

        oss << "## Time-Step Metrics\n\n";
        oss << "| Step | RMSE (pos) | RMSE (vel) | NEES | PCRLB (pos) | PCRLB (vel) |\n";
        oss << "|------|-----------|-----------|------|------------|------------|\n";
        for (size_t k = 0; k < mean_rmse_pos.size(); ++k) {
            oss << "| " << k << " | ";
            oss << std::fixed << std::setprecision(6) << mean_rmse_pos[k] << " | ";
            oss << mean_rmse_vel[k] << " | ";
            oss << mean_nees[k] << " | ";
            oss << mean_pcrlb_pos[k] << " | ";
            oss << mean_pcrlb_vel[k] << " |\n";
        }
        return oss.str();
    }

    // Write results to Markdown file
    void writeMarkdown(const std::string& filename) const {
        std::ofstream ofs(filename);
        ofs << toMarkdown();
    }

    // Write results to CSV
    std::string toCSV() const {
        std::ostringstream oss;
        oss << "step,rmse_pos,rmse_vel,nees,pcrlb_pos,pcrlb_vel,std_rmse_pos,std_rmse_vel,std_nees\n";
        for (size_t k = 0; k < mean_rmse_pos.size(); ++k) {
            oss << k << ",";
            oss << std::fixed << std::setprecision(8) << mean_rmse_pos[k] << ",";
            oss << mean_rmse_vel[k] << ",";
            oss << mean_nees[k] << ",";
            oss << mean_pcrlb_pos[k] << ",";
            oss << mean_pcrlb_vel[k] << ",";
            oss << std_rmse_pos[k] << ",";
            oss << std_rmse_vel[k] << ",";
            oss << std_nees[k] << "\n";
        }
        return oss.str();
    }
};

// Compute RMSE for position component
inline double computeRMSE(const std::vector<arma::vec>& estimates,
                          const std::vector<arma::vec>& truths,
                          const arma::uvec& indices) {
    if (estimates.size() != truths.size() || estimates.empty()) {
        return 0.0;
    }
    double sum_sq = 0.0;
    for (size_t k = 0; k < estimates.size(); ++k) {
        arma::vec diff = estimates[k](indices) - truths[k](indices);
        sum_sq += arma::dot(diff, diff);
    }
    return std::sqrt(sum_sq / estimates.size());
}

// Compute NEES (Normalized Estimation Error Squared)
inline double computeNEES(const arma::vec& estimate,
                          const arma::vec& truth,
                          const arma::mat& P) {
    if (static_cast<size_t>(P.n_rows) != estimate.n_elem ||
        static_cast<size_t>(P.n_cols) != estimate.n_elem) {
        return 0.0;
    }
    arma::vec err = estimate - truth;
    // Compute err^T * P^{-1} * err using solve to avoid matrix inversion
    arma::vec sol = arma::solve(P, err);
    return arma::as_scalar(arma::dot(err, sol));
}

// Compute PCRLB at time step k (Tichavsky et al. 1998, covariance form)
// D_k represents the PCRLB covariance at step k
inline arma::mat updatePCRLB(const arma::mat& D_k,
                             const arma::mat& F_k,
                             const arma::mat& Q_k,
                             const arma::mat& H_k,
                             const arma::mat& R_k) {
    // Predict: D_{k+1|k} = Q_k + F_k * D_k * F_k^T
    arma::mat D_pred = Q_k + F_k * D_k * F_k.t();

    // Update using Joseph form (spec:L892):
    // D_{k+1} = D_{k+1|k} - D_{k+1|k} * H^T * (H * D_{k+1|k} * H^T + R)^{-1} * H * D_{k+1|k}
    // Compute intermediate matrix: H * D_{k+1|k} * H^T + R
    arma::mat S = H_k * D_pred * H_k.t() + R_k;
    // Compute the update term using solve (more numerically stable than explicit inversion)
    arma::mat temp = arma::solve(S, H_k * D_pred);  // (S^{-1}) * H * D
    arma::mat D_update = D_pred - D_pred * H_k.t() * temp;

    return D_update;
}

// Compute ANEES (Average NEES) with chi-squared confidence bounds
inline void computeANEES(const std::vector<double>& nees_values,
                         size_t state_dim,
                         double& anees_out,
                         double& lower_bound,
                         double& upper_bound) {
    if (nees_values.empty()) {
        anees_out = 0.0;
        lower_bound = 0.0;
        upper_bound = 0.0;
        return;
    }

    // ANEES is mean of all NEES values
    double sum = 0.0;
    for (double n : nees_values) {
        sum += n;
    }
    anees_out = sum / nees_values.size();

    // Chi-squared bounds (95% confidence)
    // For N samples of chi-squared(d), the mean is approximately chi-squared(d)
    // Lower/upper bounds are centered at expected value d:
    // d ± 1.96 * sqrt(Var[mean])
    // where Var[chi-squared(d)] = 2*d
    double num_samples = static_cast<double>(nees_values.size());
    double variance = 2.0 * state_dim / num_samples;
    double std_dev = std::sqrt(variance);
    double d = static_cast<double>(state_dim);
    lower_bound = d - 1.96 * std_dev;
    upper_bound = d + 1.96 * std_dev;

    // Bounds should be positive
    if (lower_bound < 0.0) lower_bound = 0.0;
}

}  // namespace stt

#pragma GCC diagnostic pop

#endif  // STT_BENCHMARK_METRICS_HPP
