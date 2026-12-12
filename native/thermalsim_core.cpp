#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_WIN32)
#define THERMALSIM_EXPORT extern "C" __declspec(dllexport)
#else
#define THERMALSIM_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#if defined(_MSC_VER)
#define THERMALSIM_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define THERMALSIM_RESTRICT __restrict__
#else
#define THERMALSIM_RESTRICT
#endif

namespace {

#if defined(_OPENMP)
static inline int get_omp_thread_override() {
    static const int override_threads = []() -> int {
        const char* raw = std::getenv("THERMALSIM_OMP_THREADS");
        if (raw == nullptr || *raw == '\0') {
            return 0;
        }
        char* end = nullptr;
        long val = std::strtol(raw, &end, 10);
        if (end == raw || val <= 0) {
            return 0;
        }
        while (*end != '\0') {
            if (!std::isspace(static_cast<unsigned char>(*end))) {
                return 0;
            }
            ++end;
        }
        if (val > 256) {
            val = 256;
        }
        return static_cast<int>(val);
    }();
    return override_threads;
}

static inline int choose_num_threads(std::ptrdiff_t node_count) {
    if (node_count < 32768) {
        return 1;
    }
    const std::ptrdiff_t work_threads = node_count / 32768;
    const int override_threads = get_omp_thread_override();
    const int max_cap = (override_threads > 0)
        ? override_threads
        : std::min(omp_get_max_threads(), 64);
    const int cap = (work_threads >= static_cast<std::ptrdiff_t>(max_cap))
        ? max_cap
        : static_cast<int>(work_threads);
    return cap > 1 ? cap : 1;
}

static inline int choose_vec_num_threads(std::ptrdiff_t n) {
    if (n < 65536) {
        return 1;
    }
    const std::ptrdiff_t work_threads = n / 65536;
    const int override_threads = get_omp_thread_override();
    const int max_cap = (override_threads > 0)
        ? override_threads
        : std::min(omp_get_max_threads(), 64);
    const int cap = (work_threads >= static_cast<std::ptrdiff_t>(max_cap))
        ? max_cap
        : static_cast<int>(work_threads);
    return cap > 1 ? cap : 1;
}
#endif

template <typename T>
static inline bool has_valid_grid_and_conductances(
    int layer_count,
    int rows,
    int cols,
    const T* gx,
    const T* gy,
    const T* gz
) {
    if (layer_count <= 0 || rows <= 0 || cols <= 0) {
        return false;
    }
    if (
        (cols > 1 && gx == nullptr)
        || (rows > 1 && gy == nullptr)
        || (layer_count > 1 && gz == nullptr)
    ) {
        return false;
    }
    return true;
}

static inline bool has_valid_compact_inputs(
    int layer_count,
    int rows,
    int cols,
    const std::uint8_t* copper_mask,
    const float* via_enh,
    const std::uint8_t* hs_mask,
    const double* gx_lut,
    const double* gy_lut,
    const double* gz_scale,
    const double* cap_lut
) {
    if (layer_count <= 0 || rows <= 0 || cols <= 0) {
        return false;
    }
    if (
        copper_mask == nullptr
        || hs_mask == nullptr
        || cap_lut == nullptr
        || (cols > 1 && gx_lut == nullptr)
        || (rows > 1 && gy_lut == nullptr)
        || (layer_count > 1 && (via_enh == nullptr || gz_scale == nullptr))
    ) {
        return false;
    }
    return true;
}

template <typename InT, typename OutT, bool HasUp, bool HasDown, bool HasPrev, bool HasNext>
static inline void apply_structured_row_fused(
    std::ptrdiff_t n_cols,
    const InT* THERMALSIM_RESTRICT gx_row,
    const InT* THERMALSIM_RESTRICT gy_up,
    const InT* THERMALSIM_RESTRICT gy_dn,
    const InT* THERMALSIM_RESTRICT gz_prev,
    const InT* THERMALSIM_RESTRICT gz_next,
    const InT* THERMALSIM_RESTRICT b,
    const InT* THERMALSIM_RESTRICT u,
    const InT* THERMALSIM_RESTRICT u_up,
    const InT* THERMALSIM_RESTRICT u_dn,
    const InT* THERMALSIM_RESTRICT u_prev,
    const InT* THERMALSIM_RESTRICT u_next,
    OutT* THERMALSIM_RESTRICT out
) {
    auto add_yz = [&](std::ptrdiff_t col, OutT centre, OutT acc) -> OutT {
        if constexpr (HasUp && HasDown) {
            acc += static_cast<OutT>(gy_up[col]) * (centre - static_cast<OutT>(u_up[col]))
                + static_cast<OutT>(gy_dn[col]) * (centre - static_cast<OutT>(u_dn[col]));
        } else if constexpr (HasUp) {
            acc += static_cast<OutT>(gy_up[col]) * (centre - static_cast<OutT>(u_up[col]));
        } else if constexpr (HasDown) {
            acc += static_cast<OutT>(gy_dn[col]) * (centre - static_cast<OutT>(u_dn[col]));
        }
        if constexpr (HasPrev && HasNext) {
            acc += static_cast<OutT>(gz_prev[col]) * (centre - static_cast<OutT>(u_prev[col]))
                + static_cast<OutT>(gz_next[col]) * (centre - static_cast<OutT>(u_next[col]));
        } else if constexpr (HasPrev) {
            acc += static_cast<OutT>(gz_prev[col]) * (centre - static_cast<OutT>(u_prev[col]));
        } else if constexpr (HasNext) {
            acc += static_cast<OutT>(gz_next[col]) * (centre - static_cast<OutT>(u_next[col]));
        }
        return acc;
    };

    if (n_cols == 1) {
        const OutT centre = static_cast<OutT>(u[0]);
        out[0] = add_yz(0, centre, static_cast<OutT>(b[0]) * centre);
        return;
    }

    {
        const OutT u0 = static_cast<OutT>(u[0]);
        const OutT acc = static_cast<OutT>(b[0]) * u0
            + static_cast<OutT>(gx_row[0]) * (u0 - static_cast<OutT>(u[1]));
        out[0] = add_yz(0, u0, acc);
    }

    for (std::ptrdiff_t col = 1; col < n_cols - 1; ++col) {
        const OutT centre = static_cast<OutT>(u[col]);
        const OutT acc = static_cast<OutT>(b[col]) * centre
            + static_cast<OutT>(gx_row[col - 1]) * (centre - static_cast<OutT>(u[col - 1]))
            + static_cast<OutT>(gx_row[col]) * (centre - static_cast<OutT>(u[col + 1]));
        out[col] = add_yz(col, centre, acc);
    }

    {
        const std::ptrdiff_t last = n_cols - 1;
        const OutT u_last = static_cast<OutT>(u[last]);
        const OutT acc = static_cast<OutT>(b[last]) * u_last
            + static_cast<OutT>(gx_row[last - 1])
                * (u_last - static_cast<OutT>(u[last - 1]));
        out[last] = add_yz(last, u_last, acc);
    }
}

template <typename InT, typename OutT>
static inline void apply_structured_row(
    std::ptrdiff_t n_layers,
    std::ptrdiff_t n_rows,
    std::ptrdiff_t n_cols,
    std::ptrdiff_t plane,
    std::ptrdiff_t gx_stride,
    std::ptrdiff_t gy_layer_stride,
    std::ptrdiff_t layer,
    std::ptrdiff_t row,
    std::ptrdiff_t lr,
    const InT* gx,
    const InT* gy,
    const InT* gz,
    const InT* boundary_diag,
    const InT* input,
    OutT* THERMALSIM_RESTRICT out
) {
    const std::ptrdiff_t row_offset = lr * n_cols;
    const InT* THERMALSIM_RESTRICT u = input + row_offset;
    const InT* THERMALSIM_RESTRICT b = boundary_diag + row_offset;
    const InT* THERMALSIM_RESTRICT gx_row = (n_cols > 1) ? (gx + lr * gx_stride) : nullptr;

    const bool has_up = (n_rows > 1) && (row > 0);
    const bool has_down = (n_rows > 1) && (row + 1 < n_rows);
    const bool has_prev = (n_layers > 1) && (layer > 0);
    const bool has_next = (n_layers > 1) && (layer + 1 < n_layers);

    const InT* THERMALSIM_RESTRICT gy_up = has_up
        ? (gy + layer * gy_layer_stride + (row - 1) * n_cols)
        : nullptr;
    const InT* THERMALSIM_RESTRICT gy_dn = has_down
        ? (gy + layer * gy_layer_stride + row * n_cols)
        : nullptr;
    const InT* THERMALSIM_RESTRICT u_up = has_up ? (u - n_cols) : nullptr;
    const InT* THERMALSIM_RESTRICT u_dn = has_down ? (u + n_cols) : nullptr;

    const InT* THERMALSIM_RESTRICT gz_prev = has_prev
        ? (gz + ((layer - 1) * n_rows + row) * n_cols)
        : nullptr;
    const InT* THERMALSIM_RESTRICT gz_next = has_next
        ? (gz + (layer * n_rows + row) * n_cols)
        : nullptr;
    const InT* THERMALSIM_RESTRICT u_prev = has_prev ? (u - plane) : nullptr;
    const InT* THERMALSIM_RESTRICT u_next = has_next ? (u + plane) : nullptr;

    const int mask = (has_up ? 8 : 0)
        | (has_down ? 4 : 0)
        | (has_prev ? 2 : 0)
        | (has_next ? 1 : 0);

    switch (mask) {
#define THERMALSIM_DISPATCH_ROW(HU, HD, HP, HN) \
    apply_structured_row_fused<InT, OutT, (HU), (HD), (HP), (HN)>( \
        n_cols, gx_row, gy_up, gy_dn, gz_prev, gz_next, \
        b, u, u_up, u_dn, u_prev, u_next, out)
        case 0:  THERMALSIM_DISPATCH_ROW(false, false, false, false); break;
        case 1:  THERMALSIM_DISPATCH_ROW(false, false, false, true);  break;
        case 2:  THERMALSIM_DISPATCH_ROW(false, false, true,  false); break;
        case 3:  THERMALSIM_DISPATCH_ROW(false, false, true,  true);  break;
        case 4:  THERMALSIM_DISPATCH_ROW(false, true,  false, false); break;
        case 5:  THERMALSIM_DISPATCH_ROW(false, true,  false, true);  break;
        case 6:  THERMALSIM_DISPATCH_ROW(false, true,  true,  false); break;
        case 7:  THERMALSIM_DISPATCH_ROW(false, true,  true,  true);  break;
        case 8:  THERMALSIM_DISPATCH_ROW(true,  false, false, false); break;
        case 9:  THERMALSIM_DISPATCH_ROW(true,  false, false, true);  break;
        case 10: THERMALSIM_DISPATCH_ROW(true,  false, true,  false); break;
        case 11: THERMALSIM_DISPATCH_ROW(true,  false, true,  true);  break;
        case 12: THERMALSIM_DISPATCH_ROW(true,  true,  false, false); break;
        case 13: THERMALSIM_DISPATCH_ROW(true,  true,  false, true);  break;
        case 14: THERMALSIM_DISPATCH_ROW(true,  true,  true,  false); break;
        default: THERMALSIM_DISPATCH_ROW(true,  true,  true,  true);  break;
#undef THERMALSIM_DISPATCH_ROW
    }
}

template <typename VecT, bool ComputeDiag>
static inline void eval_compact_row(
    std::ptrdiff_t n_layers,
    std::ptrdiff_t n_rows,
    std::ptrdiff_t n_cols,
    std::ptrdiff_t plane,
    std::ptrdiff_t layer,
    std::ptrdiff_t row,
    std::ptrdiff_t lr,
    const std::uint8_t* copper_mask,
    const float* via_enh,
    const std::uint8_t* hs_mask,
    const double* gx_lut,
    const double* gy_lut,
    const double* gz_scale,
    const double* cap_lut,
    double pad_cap_cell,
    double top_diag,
    double bot_air_diag,
    double bot_pad_diag,
    double scale,
    const VecT* input,
    double* THERMALSIM_RESTRICT ax_out,
    double* THERMALSIM_RESTRICT full_diag_out
) {
    const bool is_top = (layer == 0);
    const bool is_bot = (layer == n_layers - 1);
    const std::ptrdiff_t row_offset = lr * n_cols;
    const std::uint8_t* THERMALSIM_RESTRICT cm = copper_mask + row_offset;
    const std::uint8_t* THERMALSIM_RESTRICT hs = hs_mask + row * n_cols;
    const VecT* THERMALSIM_RESTRICT u = input + row_offset;
    const double* THERMALSIM_RESTRICT gx_l = gx_lut + layer * 3;
    const double* THERMALSIM_RESTRICT gy_l = gy_lut + layer * 3;
    const double* THERMALSIM_RESTRICT cap_l = cap_lut + layer * 2;
    const double top_term = is_top ? top_diag : 0.0;

    auto cell_diag_mass = [&](std::ptrdiff_t col, int m_c) -> double {
        double b_diag = top_term;
        double cell_cap = cap_l[m_c];
        if (is_bot) {
            const bool is_hs = (hs[col] != 0);
            b_diag += is_hs ? bot_pad_diag : bot_air_diag;
            if (is_hs) {
                cell_cap += pad_cap_cell;
            }
        }
        return b_diag + scale * cell_cap;
    };

    if (n_cols == 1) {
        const int m_c = cm[0] != 0 ? 1 : 0;
        const double diag_mass = cell_diag_mass(0, m_c);
        ax_out[0] = diag_mass * static_cast<double>(u[0]);
        if (ComputeDiag) {
            full_diag_out[0] = diag_mass;
        }
    } else {
        int m_curr = cm[0] != 0 ? 1 : 0;
        int m_next = cm[1] != 0 ? 1 : 0;
        double g_right = gx_l[m_curr + m_next];
        {
            const double diag_mass = cell_diag_mass(0, m_curr);
            const double u0 = static_cast<double>(u[0]);
            const double u1 = static_cast<double>(u[1]);
            ax_out[0] = diag_mass * u0 + g_right * (u0 - u1);
            if (ComputeDiag) {
                full_diag_out[0] = diag_mass + g_right;
            }
        }
        for (std::ptrdiff_t col = 1; col < n_cols - 1; ++col) {
            const double g_left = g_right;
            m_curr = m_next;
            m_next = cm[col + 1] != 0 ? 1 : 0;
            g_right = gx_l[m_curr + m_next];
            const double diag_mass = cell_diag_mass(col, m_curr);
            const double u_c = static_cast<double>(u[col]);
            ax_out[col] = diag_mass * u_c
                + g_left * (u_c - static_cast<double>(u[col - 1]))
                + g_right * (u_c - static_cast<double>(u[col + 1]));
            if (ComputeDiag) {
                full_diag_out[col] = diag_mass + g_left + g_right;
            }
        }
        {
            const std::ptrdiff_t last = n_cols - 1;
            const double g_left = g_right;
            const double diag_mass = cell_diag_mass(last, m_next);
            const double u_last = static_cast<double>(u[last]);
            ax_out[last] = diag_mass * u_last
                + g_left * (u_last - static_cast<double>(u[last - 1]));
            if (ComputeDiag) {
                full_diag_out[last] = diag_mass + g_left;
            }
        }
    }

    if (n_rows > 1) {
        const bool has_up = row > 0;
        const bool has_down = row + 1 < n_rows;
        if (has_up && has_down) {
            const std::uint8_t* THERMALSIM_RESTRICT cm_up = cm - n_cols;
            const std::uint8_t* THERMALSIM_RESTRICT cm_dn = cm + n_cols;
            const VecT* THERMALSIM_RESTRICT u_up = u - n_cols;
            const VecT* THERMALSIM_RESTRICT u_dn = u + n_cols;
            for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                const int m_c = cm[col] != 0 ? 1 : 0;
                const double g_u = gy_l[m_c + (cm_up[col] != 0 ? 1 : 0)];
                const double g_d = gy_l[m_c + (cm_dn[col] != 0 ? 1 : 0)];
                const double u_c = static_cast<double>(u[col]);
                ax_out[col] += g_u * (u_c - static_cast<double>(u_up[col]))
                    + g_d * (u_c - static_cast<double>(u_dn[col]));
                if (ComputeDiag) {
                    full_diag_out[col] += g_u + g_d;
                }
            }
        } else if (has_up) {
            const std::uint8_t* THERMALSIM_RESTRICT cm_up = cm - n_cols;
            const VecT* THERMALSIM_RESTRICT u_up = u - n_cols;
            for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                const int m_c = cm[col] != 0 ? 1 : 0;
                const double g_u = gy_l[m_c + (cm_up[col] != 0 ? 1 : 0)];
                ax_out[col] += g_u * (static_cast<double>(u[col]) - static_cast<double>(u_up[col]));
                if (ComputeDiag) {
                    full_diag_out[col] += g_u;
                }
            }
        } else if (has_down) {
            const std::uint8_t* THERMALSIM_RESTRICT cm_dn = cm + n_cols;
            const VecT* THERMALSIM_RESTRICT u_dn = u + n_cols;
            for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                const int m_c = cm[col] != 0 ? 1 : 0;
                const double g_d = gy_l[m_c + (cm_dn[col] != 0 ? 1 : 0)];
                ax_out[col] += g_d * (static_cast<double>(u[col]) - static_cast<double>(u_dn[col]));
                if (ComputeDiag) {
                    full_diag_out[col] += g_d;
                }
            }
        }
    }

    if (n_layers > 1) {
        const float* THERMALSIM_RESTRICT ve_row = via_enh + row * n_cols;
        const bool has_prev = layer > 0;
        const bool has_next = layer + 1 < n_layers;
        if (has_prev && has_next) {
            const double s_p = gz_scale[layer - 1];
            const double s_n = gz_scale[layer];
            const VecT* THERMALSIM_RESTRICT u_prev = u - plane;
            const VecT* THERMALSIM_RESTRICT u_next = u + plane;
            for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                const double ve = static_cast<double>(ve_row[col]);
                const double g_p = s_p * ve;
                const double g_n = s_n * ve;
                const double u_c = static_cast<double>(u[col]);
                ax_out[col] += g_p * (u_c - static_cast<double>(u_prev[col]))
                    + g_n * (u_c - static_cast<double>(u_next[col]));
                if (ComputeDiag) {
                    full_diag_out[col] += g_p + g_n;
                }
            }
        } else if (has_prev) {
            const double s_p = gz_scale[layer - 1];
            const VecT* THERMALSIM_RESTRICT u_prev = u - plane;
            for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                const double g_p = s_p * static_cast<double>(ve_row[col]);
                ax_out[col] += g_p * (static_cast<double>(u[col]) - static_cast<double>(u_prev[col]));
                if (ComputeDiag) {
                    full_diag_out[col] += g_p;
                }
            }
        } else if (has_next) {
            const double s_n = gz_scale[layer];
            const VecT* THERMALSIM_RESTRICT u_next = u + plane;
            for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                const double g_n = s_n * static_cast<double>(ve_row[col]);
                ax_out[col] += g_n * (static_cast<double>(u[col]) - static_cast<double>(u_next[col]));
                if (ComputeDiag) {
                    full_diag_out[col] += g_n;
                }
            }
        }
    }
}

static inline void compute_compact_full_diag_row(
    std::ptrdiff_t n_layers,
    std::ptrdiff_t n_rows,
    std::ptrdiff_t n_cols,
    std::ptrdiff_t layer,
    std::ptrdiff_t row,
    std::ptrdiff_t lr,
    const std::uint8_t* copper_mask,
    const float* via_enh,
    const std::uint8_t* hs_mask,
    const double* gx_lut,
    const double* gy_lut,
    const double* gz_scale,
    const double* cap_lut,
    double pad_cap_cell,
    double top_diag,
    double bot_air_diag,
    double bot_pad_diag,
    double scale,
    double* THERMALSIM_RESTRICT full_diag_out
) {
    const bool is_top = (layer == 0);
    const bool is_bot = (layer == n_layers - 1);
    const std::ptrdiff_t row_offset = lr * n_cols;
    const std::uint8_t* THERMALSIM_RESTRICT cm = copper_mask + row_offset;
    const std::uint8_t* THERMALSIM_RESTRICT hs = hs_mask + row * n_cols;
    const double* THERMALSIM_RESTRICT gx_l = gx_lut + layer * 3;
    const double* THERMALSIM_RESTRICT gy_l = gy_lut + layer * 3;
    const double* THERMALSIM_RESTRICT cap_l = cap_lut + layer * 2;
    const double top_term = is_top ? top_diag : 0.0;

    auto cell_diag_mass = [&](std::ptrdiff_t col, int m_c) -> double {
        double b_diag = top_term;
        double cell_cap = cap_l[m_c];
        if (is_bot) {
            const bool is_hs = (hs[col] != 0);
            b_diag += is_hs ? bot_pad_diag : bot_air_diag;
            if (is_hs) {
                cell_cap += pad_cap_cell;
            }
        }
        return b_diag + scale * cell_cap;
    };

    if (n_cols == 1) {
        const int m_c = cm[0] != 0 ? 1 : 0;
        full_diag_out[0] = cell_diag_mass(0, m_c);
    } else {
        int m_curr = cm[0] != 0 ? 1 : 0;
        int m_next = cm[1] != 0 ? 1 : 0;
        double g_right = gx_l[m_curr + m_next];
        full_diag_out[0] = cell_diag_mass(0, m_curr) + g_right;
        for (std::ptrdiff_t col = 1; col < n_cols - 1; ++col) {
            const double g_left = g_right;
            m_curr = m_next;
            m_next = cm[col + 1] != 0 ? 1 : 0;
            g_right = gx_l[m_curr + m_next];
            full_diag_out[col] = cell_diag_mass(col, m_curr) + g_left + g_right;
        }
        full_diag_out[n_cols - 1] = cell_diag_mass(n_cols - 1, m_next) + g_right;
    }

    if (n_rows > 1) {
        const bool has_up = row > 0;
        const bool has_down = row + 1 < n_rows;
        if (has_up && has_down) {
            const std::uint8_t* THERMALSIM_RESTRICT cm_up = cm - n_cols;
            const std::uint8_t* THERMALSIM_RESTRICT cm_dn = cm + n_cols;
            for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                const int m_c = cm[col] != 0 ? 1 : 0;
                full_diag_out[col] += gy_l[m_c + (cm_up[col] != 0 ? 1 : 0)]
                    + gy_l[m_c + (cm_dn[col] != 0 ? 1 : 0)];
            }
        } else if (has_up) {
            const std::uint8_t* THERMALSIM_RESTRICT cm_up = cm - n_cols;
            for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                const int m_c = cm[col] != 0 ? 1 : 0;
                full_diag_out[col] += gy_l[m_c + (cm_up[col] != 0 ? 1 : 0)];
            }
        } else if (has_down) {
            const std::uint8_t* THERMALSIM_RESTRICT cm_dn = cm + n_cols;
            for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                const int m_c = cm[col] != 0 ? 1 : 0;
                full_diag_out[col] += gy_l[m_c + (cm_dn[col] != 0 ? 1 : 0)];
            }
        }
    }

    if (n_layers > 1) {
        const float* THERMALSIM_RESTRICT ve_row = via_enh + row * n_cols;
        const double z_factor = (layer > 0 ? gz_scale[layer - 1] : 0.0)
            + (layer + 1 < n_layers ? gz_scale[layer] : 0.0);
        for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
            full_diag_out[col] += z_factor * static_cast<double>(ve_row[col]);
        }
    }
}

template <typename T>
static inline int prolong_add_2x2_impl(
    int layer_count,
    int rows,
    int cols,
    const T* coarse_x,
    T* fine_x
) {
    if (
        layer_count <= 0 || rows <= 0 || cols <= 0
        || coarse_x == nullptr || fine_x == nullptr
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t total_rows = n_layers * n_rows;
    const std::ptrdiff_t coarse_rows = (n_rows + 1) / 2;
    const std::ptrdiff_t coarse_cols = (n_cols + 1) / 2;
    const std::ptrdiff_t full_coarse_cols = n_cols / 2;
    const bool has_odd_col = (n_cols & 1) != 0;

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * n_rows * n_cols);
    #pragma omp parallel for schedule(static) if(n_threads > 1) num_threads(n_threads)
#endif
    for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
        const std::ptrdiff_t layer = lr / n_rows;
        const std::ptrdiff_t row = lr - layer * n_rows;
        const std::ptrdiff_t cr = row >> 1;

        const T* THERMALSIM_RESTRICT src = coarse_x + (layer * coarse_rows + cr) * coarse_cols;
        T* THERMALSIM_RESTRICT dst = fine_x + lr * n_cols;

        for (std::ptrdiff_t cc = 0; cc < full_coarse_cols; ++cc) {
            const T val = src[cc];
            dst[2 * cc] += val;
            dst[2 * cc + 1] += val;
        }
        if (has_odd_col) {
            dst[n_cols - 1] += src[full_coarse_cols];
        }
    }
    return 0;
}

template <typename T>
struct ScopedBuffer {
    T* ptr = nullptr;
    std::size_t cap = 0;

    ScopedBuffer() = default;
    ScopedBuffer(const ScopedBuffer&) = delete;
    ScopedBuffer& operator=(const ScopedBuffer&) = delete;

    ~ScopedBuffer() {
        delete[] ptr;
    }

    bool reserve_discard(std::size_t needed) {
        if (needed <= cap) {
            return true;
        }
        std::size_t new_cap = (cap == 0) ? 256 : cap;
        while (new_cap < needed) {
            if (new_cap > (std::size_t(-1) / 2)) {
                new_cap = needed;
                break;
            }
            new_cap *= 2;
        }
        T* next = new (std::nothrow) T[new_cap];
        if (next == nullptr) {
            return false;
        }
        delete[] ptr;
        ptr = next;
        cap = new_cap;
        return true;
    }

    bool ensure_preserve(std::size_t used, std::size_t needed) {
        if (needed <= cap) {
            return true;
        }
        std::size_t new_cap = (cap == 0) ? 256 : cap;
        while (new_cap < needed) {
            if (new_cap > (std::size_t(-1) / 2)) {
                new_cap = needed;
                break;
            }
            new_cap *= 2;
        }
        T* next = new (std::nothrow) T[new_cap];
        if (next == nullptr) {
            return false;
        }
        if (ptr != nullptr && used > 0) {
            std::memcpy(next, ptr, used * sizeof(T));
        }
        delete[] ptr;
        ptr = next;
        cap = new_cap;
        return true;
    }
};

struct CoarsePair {
    std::int32_t col;
    float val;
};

}  // namespace

THERMALSIM_EXPORT int thermalsim_core_version() {
    return 6;
}

THERMALSIM_EXPORT int thermalsim_apply_structured(
    int layer_count,
    int rows,
    int cols,
    const double* gx,
    const double* gy,
    const double* gz,
    const double* boundary_diag,
    const double* input,
    double* output
) {
    if (
        !has_valid_grid_and_conductances(layer_count, rows, cols, gx, gy, gz)
        || boundary_diag == nullptr || input == nullptr || output == nullptr
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t plane = n_rows * n_cols;
    const std::ptrdiff_t total_rows = n_layers * n_rows;
    const std::ptrdiff_t gx_stride = n_cols - 1;
    const std::ptrdiff_t gy_layer_stride = (n_rows - 1) * n_cols;

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * plane);
    #pragma omp parallel for schedule(static) if(n_threads > 1) num_threads(n_threads)
#endif
    for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
        const std::ptrdiff_t layer = lr / n_rows;
        const std::ptrdiff_t row = lr - layer * n_rows;
        apply_structured_row(
            n_layers,
            n_rows,
            n_cols,
            plane,
            gx_stride,
            gy_layer_stride,
            layer,
            row,
            lr,
            gx,
            gy,
            gz,
            boundary_diag,
            input,
            output + lr * n_cols
        );
    }
    return 0;
}

THERMALSIM_EXPORT int thermalsim_damped_jacobi(
    int layer_count,
    int rows,
    int cols,
    const double* gx,
    const double* gy,
    const double* gz,
    const double* diag_mass,
    const double* omega_inv_diag,
    const double* rhs,
    double* x,
    double* scratch,
    int iterations,
    int zero_init
) {
    if (
        !has_valid_grid_and_conductances(layer_count, rows, cols, gx, gy, gz)
        || diag_mass == nullptr || omega_inv_diag == nullptr
        || rhs == nullptr || x == nullptr || scratch == nullptr
        || iterations < 0
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t plane = n_rows * n_cols;
    const std::ptrdiff_t total_rows = n_layers * n_rows;
    const std::ptrdiff_t gx_stride = n_cols - 1;
    const std::ptrdiff_t gy_layer_stride = (n_rows - 1) * n_cols;

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * plane);
    #pragma omp parallel if(n_threads > 1) num_threads(n_threads)
#endif
    {
        int remaining = iterations;
        if (zero_init != 0) {
            if (remaining == 0) {
#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                    double* THERMALSIM_RESTRICT x_row = x + lr * n_cols;
                    for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                        x_row[col] = 0.0;
                    }
                }
            } else {
#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                    const std::ptrdiff_t row_offset = lr * n_cols;
                    double* THERMALSIM_RESTRICT x_row = x + row_offset;
                    const double* THERMALSIM_RESTRICT w_row = omega_inv_diag + row_offset;
                    const double* THERMALSIM_RESTRICT r_row = rhs + row_offset;
                    for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                        x_row[col] = w_row[col] * r_row[col];
                    }
                }
                remaining -= 1;
            }
        }

        for (int iter = 0; iter < remaining; ++iter) {
#if defined(_OPENMP)
            #pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                const std::ptrdiff_t layer = lr / n_rows;
                const std::ptrdiff_t row = lr - layer * n_rows;
                apply_structured_row(
                    n_layers,
                    n_rows,
                    n_cols,
                    plane,
                    gx_stride,
                    gy_layer_stride,
                    layer,
                    row,
                    lr,
                    gx,
                    gy,
                    gz,
                    diag_mass,
                    x,
                    scratch + lr * n_cols
                );
            }

#if defined(_OPENMP)
            #pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                const std::ptrdiff_t row_offset = lr * n_cols;
                double* THERMALSIM_RESTRICT x_row = x + row_offset;
                const double* THERMALSIM_RESTRICT w_row = omega_inv_diag + row_offset;
                const double* THERMALSIM_RESTRICT r_row = rhs + row_offset;
                const double* THERMALSIM_RESTRICT s_row = scratch + row_offset;
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    x_row[col] += w_row[col] * (r_row[col] - s_row[col]);
                }
            }
        }
    }
    return 0;
}

THERMALSIM_EXPORT int thermalsim_residual_restrict_2x2(
    int layer_count,
    int rows,
    int cols,
    const double* gx,
    const double* gy,
    const double* gz,
    const double* diag_mass,
    const double* rhs,
    const double* x,
    double* coarse_rhs
) {
    if (
        !has_valid_grid_and_conductances(layer_count, rows, cols, gx, gy, gz)
        || diag_mass == nullptr || rhs == nullptr || x == nullptr || coarse_rhs == nullptr
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t plane = n_rows * n_cols;
    const std::ptrdiff_t gx_stride = n_cols - 1;
    const std::ptrdiff_t gy_layer_stride = (n_rows - 1) * n_cols;

    const std::ptrdiff_t coarse_rows = (n_rows + 1) / 2;
    const std::ptrdiff_t coarse_cols = (n_cols + 1) / 2;
    const std::ptrdiff_t full_coarse_cols = n_cols / 2;
    const std::ptrdiff_t total_coarse_rows = n_layers * coarse_rows;
    const bool has_odd_col = (n_cols & 1) != 0;

    std::atomic<int> alloc_failed{0};

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * plane);
    #pragma omp parallel if(n_threads > 1) num_threads(n_threads)
#endif
    {
        constexpr std::ptrdiff_t kStackCols = 1024;
        double stack_row0[kStackCols];
        double stack_row1[kStackCols];
        double* heap_buf = nullptr;
        double* row0 = stack_row0;
        double* row1 = stack_row1;
        bool buf_ok = true;

        if (n_cols > kStackCols) {
            heap_buf = new (std::nothrow) double[static_cast<std::size_t>(2 * n_cols)];
            if (heap_buf != nullptr) {
                row0 = heap_buf;
                row1 = heap_buf + n_cols;
            } else {
                buf_ok = false;
                alloc_failed.store(1, std::memory_order_relaxed);
            }
        }

#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for (std::ptrdiff_t lcr = 0; lcr < total_coarse_rows; ++lcr) {
            if (!buf_ok) {
                continue;
            }
            const std::ptrdiff_t layer = lcr / coarse_rows;
            const std::ptrdiff_t cr = lcr - layer * coarse_rows;
            const std::ptrdiff_t r0 = cr * 2;
            const std::ptrdiff_t r1 = r0 + 1;
            const std::ptrdiff_t lr0 = layer * n_rows + r0;

            apply_structured_row(
                n_layers,
                n_rows,
                n_cols,
                plane,
                gx_stride,
                gy_layer_stride,
                layer,
                r0,
                lr0,
                gx,
                gy,
                gz,
                diag_mass,
                x,
                row0
            );

            const double* THERMALSIM_RESTRICT rhs0 = rhs + lr0 * n_cols;
            double* THERMALSIM_RESTRICT sum_row = row0;

            if (r1 < n_rows) {
                const std::ptrdiff_t lr1 = lr0 + 1;
                apply_structured_row(
                    n_layers,
                    n_rows,
                    n_cols,
                    plane,
                    gx_stride,
                    gy_layer_stride,
                    layer,
                    r1,
                    lr1,
                    gx,
                    gy,
                    gz,
                    diag_mass,
                    x,
                    row1
                );
                const double* THERMALSIM_RESTRICT rhs1 = rhs + lr1 * n_cols;
                const double* THERMALSIM_RESTRICT ax1 = row1;
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    sum_row[col] = (rhs0[col] - sum_row[col]) + (rhs1[col] - ax1[col]);
                }
            } else {
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    sum_row[col] = rhs0[col] - sum_row[col];
                }
            }

            double* THERMALSIM_RESTRICT dst = coarse_rhs + lcr * coarse_cols;
            for (std::ptrdiff_t cc = 0; cc < full_coarse_cols; ++cc) {
                dst[cc] = sum_row[2 * cc] + sum_row[2 * cc + 1];
            }
            if (has_odd_col) {
                dst[full_coarse_cols] = sum_row[n_cols - 1];
            }
        }

        delete[] heap_buf;
    }

    return alloc_failed.load(std::memory_order_relaxed) != 0 ? 1 : 0;
}

THERMALSIM_EXPORT int thermalsim_prolong_add_2x2(
    int layer_count,
    int rows,
    int cols,
    const double* coarse_x,
    double* fine_x
) {
    return prolong_add_2x2_impl<double>(layer_count, rows, cols, coarse_x, fine_x);
}

THERMALSIM_EXPORT int thermalsim_apply_compact(
    int layer_count,
    int rows,
    int cols,
    const std::uint8_t* copper_mask,
    const float* via_enh,
    const std::uint8_t* hs_mask,
    const double* gx_lut,
    const double* gy_lut,
    const double* gz_scale,
    const double* cap_lut,
    double pad_cap_cell,
    double top_diag,
    double bot_air_diag,
    double bot_pad_diag,
    double scale,
    const double* input,
    double* output
) {
    if (
        !has_valid_compact_inputs(
            layer_count, rows, cols, copper_mask, via_enh, hs_mask, gx_lut, gy_lut, gz_scale, cap_lut
        )
        || input == nullptr || output == nullptr
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t plane = n_rows * n_cols;
    const std::ptrdiff_t total_rows = n_layers * n_rows;

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * plane);
    #pragma omp parallel for schedule(static) if(n_threads > 1) num_threads(n_threads)
#endif
    for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
        const std::ptrdiff_t layer = lr / n_rows;
        const std::ptrdiff_t row = lr - layer * n_rows;
        eval_compact_row<double, false>(
            n_layers,
            n_rows,
            n_cols,
            plane,
            layer,
            row,
            lr,
            copper_mask,
            via_enh,
            hs_mask,
            gx_lut,
            gy_lut,
            gz_scale,
            cap_lut,
            pad_cap_cell,
            top_diag,
            bot_air_diag,
            bot_pad_diag,
            scale,
            input,
            output + lr * n_cols,
            nullptr
        );
    }
    return 0;
}

THERMALSIM_EXPORT int thermalsim_damped_jacobi_compact_f32(
    int layer_count,
    int rows,
    int cols,
    const std::uint8_t* copper_mask,
    const float* via_enh,
    const std::uint8_t* hs_mask,
    const double* gx_lut,
    const double* gy_lut,
    const double* gz_scale,
    const double* cap_lut,
    double pad_cap_cell,
    double top_diag,
    double bot_air_diag,
    double bot_pad_diag,
    double scale,
    double omega,
    const float* rhs,
    float* x,
    float* scratch,
    int iterations,
    int zero_init
) {
    if (
        !has_valid_compact_inputs(
            layer_count, rows, cols, copper_mask, via_enh, hs_mask, gx_lut, gy_lut, gz_scale, cap_lut
        )
        || rhs == nullptr || x == nullptr || scratch == nullptr || iterations < 0
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t plane = n_rows * n_cols;
    const std::ptrdiff_t total_rows = n_layers * n_rows;

    std::atomic<int> alloc_failed{0};

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * plane);
    #pragma omp parallel if(n_threads > 1) num_threads(n_threads)
#endif
    {
        constexpr std::ptrdiff_t kStackCols = 1024;
        double stack_ax[kStackCols];
        double stack_diag[kStackCols];
        double* heap_buf = nullptr;
        double* ax_buf = stack_ax;
        double* diag_buf = stack_diag;
        bool buf_ok = true;

        if (n_cols > kStackCols && iterations > 0) {
            heap_buf = new (std::nothrow) double[static_cast<std::size_t>(2 * n_cols)];
            if (heap_buf != nullptr) {
                ax_buf = heap_buf;
                diag_buf = heap_buf + n_cols;
            } else {
                buf_ok = false;
                alloc_failed.store(1, std::memory_order_relaxed);
            }
        }

        int remaining = iterations;
        if (zero_init != 0) {
            if (remaining == 0) {
#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                    float* THERMALSIM_RESTRICT x_row = x + lr * n_cols;
                    for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                        x_row[col] = 0.0f;
                    }
                }
            } else {
#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                    if (!buf_ok) {
                        continue;
                    }
                    const std::ptrdiff_t layer = lr / n_rows;
                    const std::ptrdiff_t row = lr - layer * n_rows;
                    compute_compact_full_diag_row(
                        n_layers,
                        n_rows,
                        n_cols,
                        layer,
                        row,
                        lr,
                        copper_mask,
                        via_enh,
                        hs_mask,
                        gx_lut,
                        gy_lut,
                        gz_scale,
                        cap_lut,
                        pad_cap_cell,
                        top_diag,
                        bot_air_diag,
                        bot_pad_diag,
                        scale,
                        diag_buf
                    );
                    const std::ptrdiff_t row_offset = lr * n_cols;
                    float* THERMALSIM_RESTRICT x_row = x + row_offset;
                    const float* THERMALSIM_RESTRICT r_row = rhs + row_offset;
                    for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                        const double fd = diag_buf[col];
                        const double w_inv = (std::fabs(fd) > 1e-30) ? (omega / fd) : 0.0;
                        x_row[col] = static_cast<float>(w_inv * static_cast<double>(r_row[col]));
                    }
                }
                remaining -= 1;
            }
        }

        float* src = x;
        float* dst = scratch;
        for (int iter = 0; iter < remaining; ++iter) {
#if defined(_OPENMP)
            #pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                if (!buf_ok) {
                    continue;
                }
                const std::ptrdiff_t layer = lr / n_rows;
                const std::ptrdiff_t row = lr - layer * n_rows;
                eval_compact_row<float, true>(
                    n_layers,
                    n_rows,
                    n_cols,
                    plane,
                    layer,
                    row,
                    lr,
                    copper_mask,
                    via_enh,
                    hs_mask,
                    gx_lut,
                    gy_lut,
                    gz_scale,
                    cap_lut,
                    pad_cap_cell,
                    top_diag,
                    bot_air_diag,
                    bot_pad_diag,
                    scale,
                    src,
                    ax_buf,
                    diag_buf
                );
                const std::ptrdiff_t row_offset = lr * n_cols;
                const float* THERMALSIM_RESTRICT src_row = src + row_offset;
                const float* THERMALSIM_RESTRICT r_row = rhs + row_offset;
                float* THERMALSIM_RESTRICT dst_row = dst + row_offset;
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    const double fd = diag_buf[col];
                    const double w_inv = (std::fabs(fd) > 1e-30) ? (omega / fd) : 0.0;
                    dst_row[col] = static_cast<float>(
                        static_cast<double>(src_row[col])
                        + w_inv * (static_cast<double>(r_row[col]) - ax_buf[col])
                    );
                }
            }
            float* tmp = src;
            src = dst;
            dst = tmp;
        }

        if (src != x) {
#if defined(_OPENMP)
            #pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                const std::ptrdiff_t row_offset = lr * n_cols;
                float* THERMALSIM_RESTRICT x_row = x + row_offset;
                const float* THERMALSIM_RESTRICT s_row = src + row_offset;
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    x_row[col] = s_row[col];
                }
            }
        }

        delete[] heap_buf;
    }

    return alloc_failed.load(std::memory_order_relaxed) != 0 ? 1 : 0;
}

THERMALSIM_EXPORT int thermalsim_residual_restrict_2x2_compact_f32(
    int layer_count,
    int rows,
    int cols,
    const std::uint8_t* copper_mask,
    const float* via_enh,
    const std::uint8_t* hs_mask,
    const double* gx_lut,
    const double* gy_lut,
    const double* gz_scale,
    const double* cap_lut,
    double pad_cap_cell,
    double top_diag,
    double bot_air_diag,
    double bot_pad_diag,
    double scale,
    const float* rhs,
    const float* x,
    float* coarse_rhs
) {
    if (
        !has_valid_compact_inputs(
            layer_count, rows, cols, copper_mask, via_enh, hs_mask, gx_lut, gy_lut, gz_scale, cap_lut
        )
        || rhs == nullptr || x == nullptr || coarse_rhs == nullptr
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t plane = n_rows * n_cols;
    const std::ptrdiff_t coarse_rows = (n_rows + 1) / 2;
    const std::ptrdiff_t coarse_cols = (n_cols + 1) / 2;
    const std::ptrdiff_t full_coarse_cols = n_cols / 2;
    const std::ptrdiff_t total_coarse_rows = n_layers * coarse_rows;
    const bool has_odd_col = (n_cols & 1) != 0;

    std::atomic<int> alloc_failed{0};

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * plane);
    #pragma omp parallel if(n_threads > 1) num_threads(n_threads)
#endif
    {
        constexpr std::ptrdiff_t kStackCols = 1024;
        double stack_row0[kStackCols];
        double stack_row1[kStackCols];
        double* heap_buf = nullptr;
        double* row0 = stack_row0;
        double* row1 = stack_row1;
        bool buf_ok = true;

        if (n_cols > kStackCols) {
            heap_buf = new (std::nothrow) double[static_cast<std::size_t>(2 * n_cols)];
            if (heap_buf != nullptr) {
                row0 = heap_buf;
                row1 = heap_buf + n_cols;
            } else {
                buf_ok = false;
                alloc_failed.store(1, std::memory_order_relaxed);
            }
        }

#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for (std::ptrdiff_t lcr = 0; lcr < total_coarse_rows; ++lcr) {
            if (!buf_ok) {
                continue;
            }
            const std::ptrdiff_t layer = lcr / coarse_rows;
            const std::ptrdiff_t cr = lcr - layer * coarse_rows;
            const std::ptrdiff_t r0 = cr * 2;
            const std::ptrdiff_t r1 = r0 + 1;
            const std::ptrdiff_t lr0 = layer * n_rows + r0;

            eval_compact_row<float, false>(
                n_layers,
                n_rows,
                n_cols,
                plane,
                layer,
                r0,
                lr0,
                copper_mask,
                via_enh,
                hs_mask,
                gx_lut,
                gy_lut,
                gz_scale,
                cap_lut,
                pad_cap_cell,
                top_diag,
                bot_air_diag,
                bot_pad_diag,
                scale,
                x,
                row0,
                nullptr
            );

            const float* THERMALSIM_RESTRICT rhs0 = rhs + lr0 * n_cols;
            double* THERMALSIM_RESTRICT sum_row = row0;

            if (r1 < n_rows) {
                const std::ptrdiff_t lr1 = lr0 + 1;
                eval_compact_row<float, false>(
                    n_layers,
                    n_rows,
                    n_cols,
                    plane,
                    layer,
                    r1,
                    lr1,
                    copper_mask,
                    via_enh,
                    hs_mask,
                    gx_lut,
                    gy_lut,
                    gz_scale,
                    cap_lut,
                    pad_cap_cell,
                    top_diag,
                    bot_air_diag,
                    bot_pad_diag,
                    scale,
                    x,
                    row1,
                    nullptr
                );
                const float* THERMALSIM_RESTRICT rhs1 = rhs + lr1 * n_cols;
                const double* THERMALSIM_RESTRICT ax1 = row1;
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    sum_row[col] = (static_cast<double>(rhs0[col]) - sum_row[col])
                        + (static_cast<double>(rhs1[col]) - ax1[col]);
                }
            } else {
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    sum_row[col] = static_cast<double>(rhs0[col]) - sum_row[col];
                }
            }

            float* THERMALSIM_RESTRICT dst = coarse_rhs + lcr * coarse_cols;
            for (std::ptrdiff_t cc = 0; cc < full_coarse_cols; ++cc) {
                dst[cc] = static_cast<float>(sum_row[2 * cc] + sum_row[2 * cc + 1]);
            }
            if (has_odd_col) {
                dst[full_coarse_cols] = static_cast<float>(sum_row[n_cols - 1]);
            }
        }

        delete[] heap_buf;
    }

    return alloc_failed.load(std::memory_order_relaxed) != 0 ? 1 : 0;
}

THERMALSIM_EXPORT int thermalsim_coarsen_compact_to_f32(
    int layer_count,
    int rows,
    int cols,
    const std::uint8_t* copper_mask,
    const float* via_enh,
    const std::uint8_t* hs_mask,
    const double* gx_lut,
    const double* gy_lut,
    const double* gz_scale,
    const double* cap_lut,
    double pad_cap_cell,
    double top_diag,
    double bot_air_diag,
    double bot_pad_diag,
    float* gx_c,
    float* gy_c,
    float* gz_c,
    float* boundary_c,
    float* stiffness_diag_c,
    float* cap_c
) {
    if (
        !has_valid_compact_inputs(
            layer_count, rows, cols, copper_mask, via_enh, hs_mask, gx_lut, gy_lut, gz_scale, cap_lut
        )
        || boundary_c == nullptr || stiffness_diag_c == nullptr || cap_c == nullptr
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t coarse_rows = (n_rows + 1) / 2;
    const std::ptrdiff_t coarse_cols = (n_cols + 1) / 2;
    const std::ptrdiff_t total_coarse_rows = n_layers * coarse_rows;

    if (
        (coarse_cols > 1 && gx_c == nullptr)
        || (coarse_rows > 1 && gy_c == nullptr)
        || (n_layers > 1 && gz_c == nullptr)
    ) {
        return 1;
    }

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * n_rows * n_cols);
    #pragma omp parallel if(n_threads > 1) num_threads(n_threads)
#endif
    {
#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for (std::ptrdiff_t lcr = 0; lcr < total_coarse_rows; ++lcr) {
            const std::ptrdiff_t layer = lcr / coarse_rows;
            const std::ptrdiff_t cr = lcr - layer * coarse_rows;
            const std::ptrdiff_t r0 = cr * 2;
            const std::ptrdiff_t r1 = r0 + 1;
            const bool has_r1 = r1 < n_rows;

            const bool is_top = (layer == 0);
            const bool is_bot = (layer == n_layers - 1);
            const double top_term = is_top ? top_diag : 0.0;

            const std::uint8_t* THERMALSIM_RESTRICT cm0 = copper_mask + (layer * n_rows + r0) * n_cols;
            const std::uint8_t* THERMALSIM_RESTRICT cm1 = has_r1 ? (cm0 + n_cols) : nullptr;
            const std::uint8_t* THERMALSIM_RESTRICT hs0 = hs_mask + r0 * n_cols;
            const std::uint8_t* THERMALSIM_RESTRICT hs1 = has_r1 ? (hs0 + n_cols) : nullptr;
            const float* THERMALSIM_RESTRICT ve0 = (n_layers > 1) ? (via_enh + r0 * n_cols) : nullptr;
            const float* THERMALSIM_RESTRICT ve1 = (n_layers > 1 && has_r1) ? (ve0 + n_cols) : nullptr;

            const double* THERMALSIM_RESTRICT gx_l = gx_lut + layer * 3;
            const double* THERMALSIM_RESTRICT gy_l = gy_lut + layer * 3;
            const double* THERMALSIM_RESTRICT cap_l = cap_lut + layer * 2;

            const bool do_gy = (coarse_rows > 1) && (cr + 1 < coarse_rows);
            const std::uint8_t* THERMALSIM_RESTRICT cm_r1 = do_gy ? (copper_mask + (layer * n_rows + r1) * n_cols) : nullptr;
            const std::uint8_t* THERMALSIM_RESTRICT cm_r2 = do_gy ? (cm_r1 + n_cols) : nullptr;
            const bool do_gz = (n_layers > 1) && (layer + 1 < n_layers);
            const double gz_s = do_gz ? gz_scale[layer] : 0.0;

            float* THERMALSIM_RESTRICT b_dst = boundary_c + lcr * coarse_cols;
            float* THERMALSIM_RESTRICT c_dst = cap_c + lcr * coarse_cols;
            float* THERMALSIM_RESTRICT gx_dst = (coarse_cols > 1) ? (gx_c + lcr * (coarse_cols - 1)) : nullptr;
            float* THERMALSIM_RESTRICT gy_dst = do_gy
                ? (gy_c + (layer * (coarse_rows - 1) + cr) * coarse_cols)
                : nullptr;
            float* THERMALSIM_RESTRICT gz_dst = do_gz
                ? (gz_c + (layer * coarse_rows + cr) * coarse_cols)
                : nullptr;

            for (std::ptrdiff_t cc = 0; cc < coarse_cols; ++cc) {
                const std::ptrdiff_t c0 = cc * 2;
                const std::ptrdiff_t c1 = c0 + 1;
                const bool has_c1 = c1 < n_cols;

                const int m00 = cm0[c0] != 0 ? 1 : 0;
                double b_sum = top_term;
                double cap_sum = cap_l[m00];
                if (is_bot) {
                    const bool is_hs = (hs0[c0] != 0);
                    b_sum += is_hs ? bot_pad_diag : bot_air_diag;
                    if (is_hs) {
                        cap_sum += pad_cap_cell;
                    }
                }
                if (has_c1) {
                    const int m01 = cm0[c1] != 0 ? 1 : 0;
                    b_sum += top_term;
                    cap_sum += cap_l[m01];
                    if (is_bot) {
                        const bool is_hs = (hs0[c1] != 0);
                        b_sum += is_hs ? bot_pad_diag : bot_air_diag;
                        if (is_hs) {
                            cap_sum += pad_cap_cell;
                        }
                    }
                }
                if (has_r1) {
                    const int m10 = cm1[c0] != 0 ? 1 : 0;
                    b_sum += top_term;
                    cap_sum += cap_l[m10];
                    if (is_bot) {
                        const bool is_hs = (hs1[c0] != 0);
                        b_sum += is_hs ? bot_pad_diag : bot_air_diag;
                        if (is_hs) {
                            cap_sum += pad_cap_cell;
                        }
                    }
                    if (has_c1) {
                        const int m11 = cm1[c1] != 0 ? 1 : 0;
                        b_sum += top_term;
                        cap_sum += cap_l[m11];
                        if (is_bot) {
                            const bool is_hs = (hs1[c1] != 0);
                            b_sum += is_hs ? bot_pad_diag : bot_air_diag;
                            if (is_hs) {
                                cap_sum += pad_cap_cell;
                            }
                        }
                    }
                }
                b_dst[cc] = static_cast<float>(b_sum);
                c_dst[cc] = static_cast<float>(cap_sum);

                if (coarse_cols > 1 && cc + 1 < coarse_cols) {
                    const std::ptrdiff_t c_left = c1;
                    const std::ptrdiff_t c_right = c1 + 1;
                    double gx_sum = gx_l[(cm0[c_left] != 0 ? 1 : 0) + (cm0[c_right] != 0 ? 1 : 0)];
                    if (has_r1) {
                        gx_sum += gx_l[(cm1[c_left] != 0 ? 1 : 0) + (cm1[c_right] != 0 ? 1 : 0)];
                    }
                    gx_dst[cc] = static_cast<float>(gx_sum);
                }

                if (do_gy) {
                    double gy_sum = gy_l[(cm_r1[c0] != 0 ? 1 : 0) + (cm_r2[c0] != 0 ? 1 : 0)];
                    if (has_c1) {
                        gy_sum += gy_l[(cm_r1[c1] != 0 ? 1 : 0) + (cm_r2[c1] != 0 ? 1 : 0)];
                    }
                    gy_dst[cc] = static_cast<float>(gy_sum);
                }

                if (do_gz) {
                    double ve_sum = static_cast<double>(ve0[c0]);
                    if (has_c1) {
                        ve_sum += static_cast<double>(ve0[c1]);
                    }
                    if (has_r1) {
                        ve_sum += static_cast<double>(ve1[c0]);
                        if (has_c1) {
                            ve_sum += static_cast<double>(ve1[c1]);
                        }
                    }
                    gz_dst[cc] = static_cast<float>(gz_s * ve_sum);
                }
            }
        }

#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for (std::ptrdiff_t lcr = 0; lcr < total_coarse_rows; ++lcr) {
            const std::ptrdiff_t layer = lcr / coarse_rows;
            const std::ptrdiff_t cr = lcr - layer * coarse_rows;
            const float* THERMALSIM_RESTRICT b_row = boundary_c + lcr * coarse_cols;
            float* THERMALSIM_RESTRICT diag_row = stiffness_diag_c + lcr * coarse_cols;

            const float* THERMALSIM_RESTRICT gx_row = (coarse_cols > 1)
                ? (gx_c + lcr * (coarse_cols - 1))
                : nullptr;
            const float* THERMALSIM_RESTRICT gy_up = (coarse_rows > 1 && cr > 0)
                ? (gy_c + (layer * (coarse_rows - 1) + (cr - 1)) * coarse_cols)
                : nullptr;
            const float* THERMALSIM_RESTRICT gy_dn = (coarse_rows > 1 && cr + 1 < coarse_rows)
                ? (gy_c + (layer * (coarse_rows - 1) + cr) * coarse_cols)
                : nullptr;
            const float* THERMALSIM_RESTRICT gz_prev = (n_layers > 1 && layer > 0)
                ? (gz_c + ((layer - 1) * coarse_rows + cr) * coarse_cols)
                : nullptr;
            const float* THERMALSIM_RESTRICT gz_next = (n_layers > 1 && layer + 1 < n_layers)
                ? (gz_c + (layer * coarse_rows + cr) * coarse_cols)
                : nullptr;

            for (std::ptrdiff_t cc = 0; cc < coarse_cols; ++cc) {
                double d = static_cast<double>(b_row[cc]);
                if (gx_row != nullptr) {
                    if (cc > 0) {
                        d += static_cast<double>(gx_row[cc - 1]);
                    }
                    if (cc + 1 < coarse_cols) {
                        d += static_cast<double>(gx_row[cc]);
                    }
                }
                if (gy_up != nullptr) {
                    d += static_cast<double>(gy_up[cc]);
                }
                if (gy_dn != nullptr) {
                    d += static_cast<double>(gy_dn[cc]);
                }
                if (gz_prev != nullptr) {
                    d += static_cast<double>(gz_prev[cc]);
                }
                if (gz_next != nullptr) {
                    d += static_cast<double>(gz_next[cc]);
                }
                diag_row[cc] = static_cast<float>(d);
            }
        }
    }

    return 0;
}

THERMALSIM_EXPORT int thermalsim_damped_jacobi_f32(
    int layer_count,
    int rows,
    int cols,
    const float* gx,
    const float* gy,
    const float* gz,
    const float* diag_mass,
    const float* omega_inv_diag,
    const float* rhs,
    float* x,
    float* scratch,
    int iterations,
    int zero_init
) {
    if (
        !has_valid_grid_and_conductances(layer_count, rows, cols, gx, gy, gz)
        || diag_mass == nullptr || omega_inv_diag == nullptr
        || rhs == nullptr || x == nullptr || scratch == nullptr
        || iterations < 0
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t plane = n_rows * n_cols;
    const std::ptrdiff_t total_rows = n_layers * n_rows;
    const std::ptrdiff_t gx_stride = n_cols - 1;
    const std::ptrdiff_t gy_layer_stride = (n_rows - 1) * n_cols;

    std::atomic<int> alloc_failed{0};

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * plane);
    #pragma omp parallel if(n_threads > 1) num_threads(n_threads)
#endif
    {
        constexpr std::ptrdiff_t kStackCols = 1024;
        double stack_ax[kStackCols];
        double* heap_buf = nullptr;
        double* ax_buf = stack_ax;
        bool buf_ok = true;

        if (n_cols > kStackCols && iterations > 0) {
            heap_buf = new (std::nothrow) double[static_cast<std::size_t>(n_cols)];
            if (heap_buf != nullptr) {
                ax_buf = heap_buf;
            } else {
                buf_ok = false;
                alloc_failed.store(1, std::memory_order_relaxed);
            }
        }

        int remaining = iterations;
        if (zero_init != 0) {
            if (remaining == 0) {
#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                    float* THERMALSIM_RESTRICT x_row = x + lr * n_cols;
                    for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                        x_row[col] = 0.0f;
                    }
                }
            } else {
#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                    const std::ptrdiff_t row_offset = lr * n_cols;
                    float* THERMALSIM_RESTRICT x_row = x + row_offset;
                    const float* THERMALSIM_RESTRICT w_row = omega_inv_diag + row_offset;
                    const float* THERMALSIM_RESTRICT r_row = rhs + row_offset;
                    for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                        x_row[col] = static_cast<float>(
                            static_cast<double>(w_row[col]) * static_cast<double>(r_row[col])
                        );
                    }
                }
                remaining -= 1;
            }
        }

        float* src = x;
        float* dst = scratch;
        for (int iter = 0; iter < remaining; ++iter) {
#if defined(_OPENMP)
            #pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                if (!buf_ok) {
                    continue;
                }
                const std::ptrdiff_t layer = lr / n_rows;
                const std::ptrdiff_t row = lr - layer * n_rows;
                apply_structured_row<float, double>(
                    n_layers,
                    n_rows,
                    n_cols,
                    plane,
                    gx_stride,
                    gy_layer_stride,
                    layer,
                    row,
                    lr,
                    gx,
                    gy,
                    gz,
                    diag_mass,
                    src,
                    ax_buf
                );
                const std::ptrdiff_t row_offset = lr * n_cols;
                const float* THERMALSIM_RESTRICT src_row = src + row_offset;
                const float* THERMALSIM_RESTRICT w_row = omega_inv_diag + row_offset;
                const float* THERMALSIM_RESTRICT r_row = rhs + row_offset;
                float* THERMALSIM_RESTRICT dst_row = dst + row_offset;
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    dst_row[col] = static_cast<float>(
                        static_cast<double>(src_row[col])
                        + static_cast<double>(w_row[col])
                            * (static_cast<double>(r_row[col]) - ax_buf[col])
                    );
                }
            }
            float* tmp = src;
            src = dst;
            dst = tmp;
        }

        if (src != x) {
#if defined(_OPENMP)
            #pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                const std::ptrdiff_t row_offset = lr * n_cols;
                float* THERMALSIM_RESTRICT x_row = x + row_offset;
                const float* THERMALSIM_RESTRICT s_row = src + row_offset;
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    x_row[col] = s_row[col];
                }
            }
        }

        delete[] heap_buf;
    }

    return alloc_failed.load(std::memory_order_relaxed) != 0 ? 1 : 0;
}

THERMALSIM_EXPORT int thermalsim_residual_restrict_2x2_f32(
    int layer_count,
    int rows,
    int cols,
    const float* gx,
    const float* gy,
    const float* gz,
    const float* diag_mass,
    const float* rhs,
    const float* x,
    float* coarse_rhs
) {
    if (
        !has_valid_grid_and_conductances(layer_count, rows, cols, gx, gy, gz)
        || diag_mass == nullptr || rhs == nullptr || x == nullptr || coarse_rhs == nullptr
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t plane = n_rows * n_cols;
    const std::ptrdiff_t gx_stride = n_cols - 1;
    const std::ptrdiff_t gy_layer_stride = (n_rows - 1) * n_cols;

    const std::ptrdiff_t coarse_rows = (n_rows + 1) / 2;
    const std::ptrdiff_t coarse_cols = (n_cols + 1) / 2;
    const std::ptrdiff_t full_coarse_cols = n_cols / 2;
    const std::ptrdiff_t total_coarse_rows = n_layers * coarse_rows;
    const bool has_odd_col = (n_cols & 1) != 0;

    std::atomic<int> alloc_failed{0};

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * plane);
    #pragma omp parallel if(n_threads > 1) num_threads(n_threads)
#endif
    {
        constexpr std::ptrdiff_t kStackCols = 1024;
        double stack_row0[kStackCols];
        double stack_row1[kStackCols];
        double* heap_buf = nullptr;
        double* row0 = stack_row0;
        double* row1 = stack_row1;
        bool buf_ok = true;

        if (n_cols > kStackCols) {
            heap_buf = new (std::nothrow) double[static_cast<std::size_t>(2 * n_cols)];
            if (heap_buf != nullptr) {
                row0 = heap_buf;
                row1 = heap_buf + n_cols;
            } else {
                buf_ok = false;
                alloc_failed.store(1, std::memory_order_relaxed);
            }
        }

#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for (std::ptrdiff_t lcr = 0; lcr < total_coarse_rows; ++lcr) {
            if (!buf_ok) {
                continue;
            }
            const std::ptrdiff_t layer = lcr / coarse_rows;
            const std::ptrdiff_t cr = lcr - layer * coarse_rows;
            const std::ptrdiff_t r0 = cr * 2;
            const std::ptrdiff_t r1 = r0 + 1;
            const std::ptrdiff_t lr0 = layer * n_rows + r0;

            apply_structured_row<float, double>(
                n_layers,
                n_rows,
                n_cols,
                plane,
                gx_stride,
                gy_layer_stride,
                layer,
                r0,
                lr0,
                gx,
                gy,
                gz,
                diag_mass,
                x,
                row0
            );

            const float* THERMALSIM_RESTRICT rhs0 = rhs + lr0 * n_cols;
            double* THERMALSIM_RESTRICT sum_row = row0;

            if (r1 < n_rows) {
                const std::ptrdiff_t lr1 = lr0 + 1;
                apply_structured_row<float, double>(
                    n_layers,
                    n_rows,
                    n_cols,
                    plane,
                    gx_stride,
                    gy_layer_stride,
                    layer,
                    r1,
                    lr1,
                    gx,
                    gy,
                    gz,
                    diag_mass,
                    x,
                    row1
                );
                const float* THERMALSIM_RESTRICT rhs1 = rhs + lr1 * n_cols;
                const double* THERMALSIM_RESTRICT ax1 = row1;
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    sum_row[col] = (static_cast<double>(rhs0[col]) - sum_row[col])
                        + (static_cast<double>(rhs1[col]) - ax1[col]);
                }
            } else {
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    sum_row[col] = static_cast<double>(rhs0[col]) - sum_row[col];
                }
            }

            float* THERMALSIM_RESTRICT dst = coarse_rhs + lcr * coarse_cols;
            for (std::ptrdiff_t cc = 0; cc < full_coarse_cols; ++cc) {
                dst[cc] = static_cast<float>(sum_row[2 * cc] + sum_row[2 * cc + 1]);
            }
            if (has_odd_col) {
                dst[full_coarse_cols] = static_cast<float>(sum_row[n_cols - 1]);
            }
        }

        delete[] heap_buf;
    }

    return alloc_failed.load(std::memory_order_relaxed) != 0 ? 1 : 0;
}

THERMALSIM_EXPORT int thermalsim_prolong_add_2x2_f32(
    int layer_count,
    int rows,
    int cols,
    const float* coarse_x,
    float* fine_x
) {
    return prolong_add_2x2_impl<float>(layer_count, rows, cols, coarse_x, fine_x);
}

THERMALSIM_EXPORT int thermalsim_apply_compact_dot(
    int layer_count,
    int rows,
    int cols,
    const std::uint8_t* copper_mask,
    const float* via_enh,
    const std::uint8_t* hs_mask,
    const double* gx_lut,
    const double* gy_lut,
    const double* gz_scale,
    const double* cap_lut,
    double pad_cap_cell,
    double top_diag,
    double bot_air_diag,
    double bot_pad_diag,
    double scale,
    const double* input,
    double* output,
    double* out_dot
) {
    if (
        !has_valid_compact_inputs(
            layer_count, rows, cols, copper_mask, via_enh, hs_mask, gx_lut, gy_lut, gz_scale, cap_lut
        )
        || input == nullptr || output == nullptr || out_dot == nullptr
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t plane = n_rows * n_cols;
    const std::ptrdiff_t total_rows = n_layers * n_rows;

    double dot_acc = 0.0;

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * plane);
    #pragma omp parallel for schedule(static) reduction(+:dot_acc) if(n_threads > 1) num_threads(n_threads)
#endif
    for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
        const std::ptrdiff_t layer = lr / n_rows;
        const std::ptrdiff_t row = lr - layer * n_rows;
        const std::ptrdiff_t row_offset = lr * n_cols;
        const double* THERMALSIM_RESTRICT in_row = input + row_offset;
        double* THERMALSIM_RESTRICT out_row = output + row_offset;
        eval_compact_row<double, false>(
            n_layers,
            n_rows,
            n_cols,
            plane,
            layer,
            row,
            lr,
            copper_mask,
            via_enh,
            hs_mask,
            gx_lut,
            gy_lut,
            gz_scale,
            cap_lut,
            pad_cap_cell,
            top_diag,
            bot_air_diag,
            bot_pad_diag,
            scale,
            input,
            out_row,
            nullptr
        );
        double row_dot = 0.0;
        for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
            row_dot += in_row[col] * out_row[col];
        }
        dot_acc += row_dot;
    }

    *out_dot = dot_acc;
    return 0;
}

THERMALSIM_EXPORT int thermalsim_pcg_update_xr_norm2(
    std::int64_t n,
    double* x,
    double* r,
    const double* p,
    const double* ap,
    double alpha,
    double* out_r_norm2
) {
    if (n < 0 || out_r_norm2 == nullptr) {
        return 1;
    }
    if (n == 0) {
        *out_r_norm2 = 0.0;
        return 0;
    }
    if (x == nullptr || r == nullptr || p == nullptr || ap == nullptr) {
        return 1;
    }

    double* THERMALSIM_RESTRICT x_ptr = x;
    double* THERMALSIM_RESTRICT r_ptr = r;
    const double* THERMALSIM_RESTRICT p_ptr = p;
    const double* THERMALSIM_RESTRICT ap_ptr = ap;
    double norm2 = 0.0;

#if defined(_OPENMP)
    const int n_threads = choose_vec_num_threads(static_cast<std::ptrdiff_t>(n));
    #pragma omp parallel for schedule(static) reduction(+:norm2) if(n_threads > 1) num_threads(n_threads)
#endif
    for (std::int64_t i = 0; i < n; ++i) {
        x_ptr[i] += alpha * p_ptr[i];
        const double ri = r_ptr[i] - alpha * ap_ptr[i];
        r_ptr[i] = ri;
        norm2 += ri * ri;
    }

    *out_r_norm2 = norm2;
    return 0;
}

THERMALSIM_EXPORT int thermalsim_pcg_update_p(
    std::int64_t n,
    double* p,
    const double* z,
    double beta
) {
    if (n < 0) {
        return 1;
    }
    if (n == 0) {
        return 0;
    }
    if (p == nullptr || z == nullptr) {
        return 1;
    }

    double* THERMALSIM_RESTRICT p_ptr = p;
    const double* THERMALSIM_RESTRICT z_ptr = z;

#if defined(_OPENMP)
    const int n_threads = choose_vec_num_threads(static_cast<std::ptrdiff_t>(n));
    #pragma omp parallel for schedule(static) if(n_threads > 1) num_threads(n_threads)
#endif
    for (std::int64_t i = 0; i < n; ++i) {
        p_ptr[i] = z_ptr[i] + beta * p_ptr[i];
    }

    return 0;
}

THERMALSIM_EXPORT int thermalsim_f64_to_f32(
    std::int64_t n,
    const double* src,
    float* dst
) {
    if (n < 0) {
        return 1;
    }
    if (n == 0) {
        return 0;
    }
    if (src == nullptr || dst == nullptr) {
        return 1;
    }

    const double* THERMALSIM_RESTRICT src_ptr = src;
    float* THERMALSIM_RESTRICT dst_ptr = dst;

#if defined(_OPENMP)
    const int n_threads = choose_vec_num_threads(static_cast<std::ptrdiff_t>(n));
    #pragma omp parallel for schedule(static) if(n_threads > 1) num_threads(n_threads)
#endif
    for (std::int64_t i = 0; i < n; ++i) {
        dst_ptr[i] = static_cast<float>(src_ptr[i]);
    }

    return 0;
}

THERMALSIM_EXPORT int thermalsim_f32_to_f64_dot(
    std::int64_t n,
    const float* src,
    const double* r,
    double* dst,
    double* out_dot
) {
    if (n < 0 || out_dot == nullptr) {
        return 1;
    }
    if (n == 0) {
        *out_dot = 0.0;
        return 0;
    }
    if (src == nullptr || r == nullptr || dst == nullptr) {
        return 1;
    }

    const float* THERMALSIM_RESTRICT src_ptr = src;
    const double* THERMALSIM_RESTRICT r_ptr = r;
    double* THERMALSIM_RESTRICT dst_ptr = dst;
    double dot_acc = 0.0;

#if defined(_OPENMP)
    const int n_threads = choose_vec_num_threads(static_cast<std::ptrdiff_t>(n));
    #pragma omp parallel for schedule(static) reduction(+:dot_acc) if(n_threads > 1) num_threads(n_threads)
#endif
    for (std::int64_t i = 0; i < n; ++i) {
        const double zi = static_cast<double>(src_ptr[i]);
        dst_ptr[i] = zi;
        dot_acc += r_ptr[i] * zi;
    }

    *out_dot = dot_acc;
    return 0;
}

THERMALSIM_EXPORT int thermalsim_dot_f64(
    std::int64_t n,
    const double* a,
    const double* b,
    double* out_dot
) {
    if (n < 0 || out_dot == nullptr) {
        return 1;
    }
    if (n == 0) {
        *out_dot = 0.0;
        return 0;
    }
    if (a == nullptr || b == nullptr) {
        return 1;
    }

    double dot_acc = 0.0;
#if defined(_OPENMP)
    const int n_threads = choose_vec_num_threads(static_cast<std::ptrdiff_t>(n));
#endif
    if (a == b) {
        const double* THERMALSIM_RESTRICT a_ptr = a;
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) reduction(+:dot_acc) if(n_threads > 1) num_threads(n_threads)
#endif
        for (std::int64_t i = 0; i < n; ++i) {
            const double ai = a_ptr[i];
            dot_acc += ai * ai;
        }
    } else {
        const double* THERMALSIM_RESTRICT a_ptr = a;
        const double* THERMALSIM_RESTRICT b_ptr = b;
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) reduction(+:dot_acc) if(n_threads > 1) num_threads(n_threads)
#endif
        for (std::int64_t i = 0; i < n; ++i) {
            dot_acc += a_ptr[i] * b_ptr[i];
        }
    }

    *out_dot = dot_acc;
    return 0;
}

THERMALSIM_EXPORT int thermalsim_rbgs_zline_compact_f32(
    int layer_count,
    int rows,
    int cols,
    const std::uint8_t* copper_mask,
    const float* via_enh,
    const std::uint8_t* hs_mask,
    const double* gx_lut,
    const double* gy_lut,
    const double* gz_scale,
    const double* cap_lut,
    double pad_cap_cell,
    double top_diag,
    double bot_air_diag,
    double bot_pad_diag,
    double scale,
    const float* rhs,
    float* x,
    int steps,
    int zero_init,
    int reverse
) {
    if (
        !has_valid_compact_inputs(
            layer_count, rows, cols, copper_mask, via_enh, hs_mask, gx_lut, gy_lut, gz_scale, cap_lut
        )
        || rhs == nullptr || x == nullptr || steps < 0
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t plane = n_rows * n_cols;

    if (steps == 0) {
        if (zero_init != 0) {
            const std::ptrdiff_t total_rows = n_layers * n_rows;
#if defined(_OPENMP)
            const int n_threads = choose_num_threads(n_layers * plane);
            #pragma omp parallel for schedule(static) if(n_threads > 1) num_threads(n_threads)
#endif
            for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                float* THERMALSIM_RESTRICT x_row = x + lr * n_cols;
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    x_row[col] = 0.0f;
                }
            }
        }
        return 0;
    }

    std::atomic<int> alloc_failed{0};

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * plane);
    #pragma omp parallel if(n_threads > 1) num_threads(n_threads)
#endif
    {
        constexpr std::ptrdiff_t kStackLayers = 32;
        double stack_c[kStackLayers];
        double stack_d[kStackLayers];
        double* heap_buf = nullptr;
        double* c_prime = stack_c;
        double* d_prime = stack_d;
        bool buf_ok = true;

        if (n_layers > kStackLayers) {
            heap_buf = new (std::nothrow) double[static_cast<std::size_t>(2 * n_layers)];
            if (heap_buf != nullptr) {
                c_prime = heap_buf;
                d_prime = heap_buf + n_layers;
            } else {
                buf_ok = false;
                alloc_failed.store(1, std::memory_order_relaxed);
            }
        }

        for (int step = 0; step < steps; ++step) {
            for (int pass = 0; pass < 2; ++pass) {
                const int color = (reverse != 0) ? (1 - pass) : pass;
                const bool skip_neighbors = (zero_init != 0 && step == 0 && pass == 0);

#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (std::ptrdiff_t row = 0; row < n_rows; ++row) {
                    if (!buf_ok) {
                        continue;
                    }
                    const bool has_up = (n_rows > 1) && (row > 0);
                    const bool has_dn = (n_rows > 1) && (row + 1 < n_rows);
                    const std::ptrdiff_t start_col = (row + color) & 1;
                    const std::ptrdiff_t row_base = row * n_cols;

                    if (n_layers == 1) {
                        const double* THERMALSIM_RESTRICT gx_l = gx_lut;
                        const double* THERMALSIM_RESTRICT gy_l = gy_lut;
                        const double* THERMALSIM_RESTRICT cap_l = cap_lut;
                        for (std::ptrdiff_t col = start_col; col < n_cols; col += 2) {
                            const std::ptrdiff_t rc = row_base + col;
                            const int m_c = (copper_mask[rc] != 0) ? 1 : 0;
                            const bool is_hs = (hs_mask[rc] != 0);
                            const bool has_left = (col > 0);
                            const bool has_right = (col + 1 < n_cols);
                            const double diag_mass = top_diag
                                + (is_hs ? bot_pad_diag : bot_air_diag)
                                + scale * (cap_l[m_c] + (is_hs ? pad_cap_cell : 0.0));
                            const double g_left = has_left
                                ? gx_l[m_c + (copper_mask[rc - 1] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_right = has_right
                                ? gx_l[m_c + (copper_mask[rc + 1] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_up = has_up
                                ? gy_l[m_c + (copper_mask[rc - n_cols] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_dn = has_dn
                                ? gy_l[m_c + (copper_mask[rc + n_cols] != 0 ? 1 : 0)]
                                : 0.0;
                            const double diag0 = diag_mass + g_left + g_right + g_up + g_dn;
                            double b0 = static_cast<double>(rhs[rc]);
                            if (!skip_neighbors) {
                                if (has_left) {
                                    b0 += g_left * static_cast<double>(x[rc - 1]);
                                }
                                if (has_right) {
                                    b0 += g_right * static_cast<double>(x[rc + 1]);
                                }
                                if (has_up) {
                                    b0 += g_up * static_cast<double>(x[rc - n_cols]);
                                }
                                if (has_dn) {
                                    b0 += g_dn * static_cast<double>(x[rc + n_cols]);
                                }
                            }
                            x[rc] = (std::fabs(diag0) > 1e-30)
                                ? static_cast<float>(b0 / diag0)
                                : 0.0f;
                        }
                        continue;
                    }

                    for (std::ptrdiff_t col = start_col; col < n_cols; col += 2) {
                        const std::ptrdiff_t rc = row_base + col;
                        const double ve = static_cast<double>(via_enh[rc]);
                        const bool is_hs = (hs_mask[rc] != 0);
                        const bool has_left = (col > 0);
                        const bool has_right = (col + 1 < n_cols);

                        // Layer 0 (top)
                        double off_prev = 0.0;
                        {
                            const std::uint8_t* cm_cell = copper_mask + rc;
                            const int m_c = (cm_cell[0] != 0) ? 1 : 0;
                            const double diag_mass = top_diag + scale * cap_lut[m_c];
                            const double g_left = has_left
                                ? gx_lut[m_c + (cm_cell[-1] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_right = has_right
                                ? gx_lut[m_c + (cm_cell[1] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_up = has_up
                                ? gy_lut[m_c + (cm_cell[-n_cols] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_dn = has_dn
                                ? gy_lut[m_c + (cm_cell[n_cols] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_next = gz_scale[0] * ve;
                            const double diag0 = diag_mass + g_left + g_right + g_up + g_dn + g_next;
                            const double off0 = -g_next;
                            double b0 = static_cast<double>(rhs[rc]);
                            if (!skip_neighbors) {
                                if (has_left) {
                                    b0 += g_left * static_cast<double>(x[rc - 1]);
                                }
                                if (has_right) {
                                    b0 += g_right * static_cast<double>(x[rc + 1]);
                                }
                                if (has_up) {
                                    b0 += g_up * static_cast<double>(x[rc - n_cols]);
                                }
                                if (has_dn) {
                                    b0 += g_dn * static_cast<double>(x[rc + n_cols]);
                                }
                            }
                            const double inv_d = (std::fabs(diag0) > 1e-30) ? (1.0 / diag0) : 0.0;
                            c_prime[0] = off0 * inv_d;
                            d_prime[0] = b0 * inv_d;
                            off_prev = off0;
                        }

                        // Interior layers 1 .. n_layers - 2
                        for (std::ptrdiff_t layer = 1; layer < n_layers - 1; ++layer) {
                            const std::ptrdiff_t idx = layer * plane + rc;
                            const std::uint8_t* cm_cell = copper_mask + idx;
                            const int m_c = (cm_cell[0] != 0) ? 1 : 0;
                            const double* THERMALSIM_RESTRICT gx_l = gx_lut + layer * 3;
                            const double* THERMALSIM_RESTRICT gy_l = gy_lut + layer * 3;
                            const double diag_mass = scale * cap_lut[layer * 2 + m_c];
                            const double g_left = has_left
                                ? gx_l[m_c + (cm_cell[-1] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_right = has_right
                                ? gx_l[m_c + (cm_cell[1] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_up = has_up
                                ? gy_l[m_c + (cm_cell[-n_cols] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_dn = has_dn
                                ? gy_l[m_c + (cm_cell[n_cols] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_prev = gz_scale[layer - 1] * ve;
                            const double g_next = gz_scale[layer] * ve;
                            const double diag_l = diag_mass + g_left + g_right + g_up + g_dn + g_prev + g_next;
                            const double off_next = -g_next;

                            double b_l = static_cast<double>(rhs[idx]);
                            if (!skip_neighbors) {
                                if (has_left) {
                                    b_l += g_left * static_cast<double>(x[idx - 1]);
                                }
                                if (has_right) {
                                    b_l += g_right * static_cast<double>(x[idx + 1]);
                                }
                                if (has_up) {
                                    b_l += g_up * static_cast<double>(x[idx - n_cols]);
                                }
                                if (has_dn) {
                                    b_l += g_dn * static_cast<double>(x[idx + n_cols]);
                                }
                            }

                            const double denom = diag_l - off_prev * c_prime[layer - 1];
                            const double inv_d = (std::fabs(denom) > 1e-30) ? (1.0 / denom) : 0.0;
                            c_prime[layer] = off_next * inv_d;
                            d_prime[layer] = (b_l - off_prev * d_prime[layer - 1]) * inv_d;
                            off_prev = off_next;
                        }

                        // Last layer n_layers - 1 (bottom)
                        double x_val = 0.0;
                        {
                            const std::ptrdiff_t last = n_layers - 1;
                            const std::ptrdiff_t idx = last * plane + rc;
                            const std::uint8_t* cm_cell = copper_mask + idx;
                            const int m_c = (cm_cell[0] != 0) ? 1 : 0;
                            const double* THERMALSIM_RESTRICT gx_l = gx_lut + last * 3;
                            const double* THERMALSIM_RESTRICT gy_l = gy_lut + last * 3;
                            const double b_diag = is_hs ? bot_pad_diag : bot_air_diag;
                            const double cell_cap = cap_lut[last * 2 + m_c]
                                + (is_hs ? pad_cap_cell : 0.0);
                            const double diag_mass = b_diag + scale * cell_cap;
                            const double g_left = has_left
                                ? gx_l[m_c + (cm_cell[-1] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_right = has_right
                                ? gx_l[m_c + (cm_cell[1] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_up = has_up
                                ? gy_l[m_c + (cm_cell[-n_cols] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_dn = has_dn
                                ? gy_l[m_c + (cm_cell[n_cols] != 0 ? 1 : 0)]
                                : 0.0;
                            const double g_prev = gz_scale[last - 1] * ve;
                            const double diag_l = diag_mass + g_left + g_right + g_up + g_dn + g_prev;

                            double b_l = static_cast<double>(rhs[idx]);
                            if (!skip_neighbors) {
                                if (has_left) {
                                    b_l += g_left * static_cast<double>(x[idx - 1]);
                                }
                                if (has_right) {
                                    b_l += g_right * static_cast<double>(x[idx + 1]);
                                }
                                if (has_up) {
                                    b_l += g_up * static_cast<double>(x[idx - n_cols]);
                                }
                                if (has_dn) {
                                    b_l += g_dn * static_cast<double>(x[idx + n_cols]);
                                }
                            }

                            const double denom = diag_l - off_prev * c_prime[last - 1];
                            x_val = (std::fabs(denom) > 1e-30)
                                ? ((b_l - off_prev * d_prime[last - 1]) / denom)
                                : 0.0;
                            x[idx] = static_cast<float>(x_val);
                        }

                        for (std::ptrdiff_t layer = n_layers - 2; layer >= 0; --layer) {
                            x_val = d_prime[layer] - c_prime[layer] * x_val;
                            x[layer * plane + rc] = static_cast<float>(x_val);
                        }
                    }
                }
            }
        }

        delete[] heap_buf;
    }

    return alloc_failed.load(std::memory_order_relaxed) != 0 ? 1 : 0;
}

THERMALSIM_EXPORT int thermalsim_rbgs_zline_f32(
    int layer_count,
    int rows,
    int cols,
    const float* gx,
    const float* gy,
    const float* gz,
    const float* diag_mass,
    const float* rhs,
    float* x,
    int steps,
    int zero_init,
    int reverse
) {
    if (
        !has_valid_grid_and_conductances(layer_count, rows, cols, gx, gy, gz)
        || diag_mass == nullptr || rhs == nullptr || x == nullptr || steps < 0
    ) {
        return 1;
    }

    const std::ptrdiff_t n_layers = static_cast<std::ptrdiff_t>(layer_count);
    const std::ptrdiff_t n_rows = static_cast<std::ptrdiff_t>(rows);
    const std::ptrdiff_t n_cols = static_cast<std::ptrdiff_t>(cols);
    const std::ptrdiff_t plane = n_rows * n_cols;
    const std::ptrdiff_t gx_stride = n_cols - 1;
    const std::ptrdiff_t gy_layer_stride = (n_rows - 1) * n_cols;

    if (steps == 0) {
        if (zero_init != 0) {
            const std::ptrdiff_t total_rows = n_layers * n_rows;
#if defined(_OPENMP)
            const int n_threads = choose_num_threads(n_layers * plane);
            #pragma omp parallel for schedule(static) if(n_threads > 1) num_threads(n_threads)
#endif
            for (std::ptrdiff_t lr = 0; lr < total_rows; ++lr) {
                float* THERMALSIM_RESTRICT x_row = x + lr * n_cols;
                for (std::ptrdiff_t col = 0; col < n_cols; ++col) {
                    x_row[col] = 0.0f;
                }
            }
        }
        return 0;
    }

    std::atomic<int> alloc_failed{0};

#if defined(_OPENMP)
    const int n_threads = choose_num_threads(n_layers * plane);
    #pragma omp parallel if(n_threads > 1) num_threads(n_threads)
#endif
    {
        constexpr std::ptrdiff_t kStackLayers = 32;
        double stack_c[kStackLayers];
        double stack_d[kStackLayers];
        double* heap_buf = nullptr;
        double* c_prime = stack_c;
        double* d_prime = stack_d;
        bool buf_ok = true;

        if (n_layers > kStackLayers) {
            heap_buf = new (std::nothrow) double[static_cast<std::size_t>(2 * n_layers)];
            if (heap_buf != nullptr) {
                c_prime = heap_buf;
                d_prime = heap_buf + n_layers;
            } else {
                buf_ok = false;
                alloc_failed.store(1, std::memory_order_relaxed);
            }
        }

        for (int step = 0; step < steps; ++step) {
            for (int pass = 0; pass < 2; ++pass) {
                const int color = (reverse != 0) ? (1 - pass) : pass;
                const bool skip_neighbors = (zero_init != 0 && step == 0 && pass == 0);

#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (std::ptrdiff_t row = 0; row < n_rows; ++row) {
                    if (!buf_ok) {
                        continue;
                    }
                    const bool has_up = (n_rows > 1) && (row > 0);
                    const bool has_dn = (n_rows > 1) && (row + 1 < n_rows);
                    const std::ptrdiff_t start_col = (row + color) & 1;
                    const std::ptrdiff_t row_base = row * n_cols;

                    if (n_layers == 1) {
                        const float* THERMALSIM_RESTRICT gx_row = (n_cols > 1)
                            ? (gx + row * gx_stride)
                            : nullptr;
                        const float* THERMALSIM_RESTRICT gy_up = has_up
                            ? (gy + (row - 1) * n_cols)
                            : nullptr;
                        const float* THERMALSIM_RESTRICT gy_dn = has_dn
                            ? (gy + row * n_cols)
                            : nullptr;
                        for (std::ptrdiff_t col = start_col; col < n_cols; col += 2) {
                            const std::ptrdiff_t rc = row_base + col;
                            const bool has_left = (col > 0);
                            const bool has_right = (col + 1 < n_cols);
                            const double g_left = has_left ? static_cast<double>(gx_row[col - 1]) : 0.0;
                            const double g_right = has_right ? static_cast<double>(gx_row[col]) : 0.0;
                            const double g_up = has_up ? static_cast<double>(gy_up[col]) : 0.0;
                            const double g_dn = has_dn ? static_cast<double>(gy_dn[col]) : 0.0;
                            const double diag0 = static_cast<double>(diag_mass[rc])
                                + g_left + g_right + g_up + g_dn;
                            double b0 = static_cast<double>(rhs[rc]);
                            if (!skip_neighbors) {
                                if (has_left) {
                                    b0 += g_left * static_cast<double>(x[rc - 1]);
                                }
                                if (has_right) {
                                    b0 += g_right * static_cast<double>(x[rc + 1]);
                                }
                                if (has_up) {
                                    b0 += g_up * static_cast<double>(x[rc - n_cols]);
                                }
                                if (has_dn) {
                                    b0 += g_dn * static_cast<double>(x[rc + n_cols]);
                                }
                            }
                            x[rc] = (std::fabs(diag0) > 1e-30)
                                ? static_cast<float>(b0 / diag0)
                                : 0.0f;
                        }
                        continue;
                    }

                    for (std::ptrdiff_t col = start_col; col < n_cols; col += 2) {
                        const std::ptrdiff_t rc = row_base + col;
                        const bool has_left = (col > 0);
                        const bool has_right = (col + 1 < n_cols);

                        double off_prev = 0.0;
                        // Layer 0
                        {
                            const double g_left = has_left
                                ? static_cast<double>(gx[row * gx_stride + (col - 1)])
                                : 0.0;
                            const double g_right = has_right
                                ? static_cast<double>(gx[row * gx_stride + col])
                                : 0.0;
                            const double g_up = has_up
                                ? static_cast<double>(gy[(row - 1) * n_cols + col])
                                : 0.0;
                            const double g_dn = has_dn
                                ? static_cast<double>(gy[row * n_cols + col])
                                : 0.0;
                            const double g_next = static_cast<double>(gz[rc]);
                            const double diag0 = static_cast<double>(diag_mass[rc])
                                + g_left + g_right + g_up + g_dn + g_next;
                            const double off0 = -g_next;
                            double b0 = static_cast<double>(rhs[rc]);
                            if (!skip_neighbors) {
                                if (has_left) {
                                    b0 += g_left * static_cast<double>(x[rc - 1]);
                                }
                                if (has_right) {
                                    b0 += g_right * static_cast<double>(x[rc + 1]);
                                }
                                if (has_up) {
                                    b0 += g_up * static_cast<double>(x[rc - n_cols]);
                                }
                                if (has_dn) {
                                    b0 += g_dn * static_cast<double>(x[rc + n_cols]);
                                }
                            }
                            const double inv_d = (std::fabs(diag0) > 1e-30) ? (1.0 / diag0) : 0.0;
                            c_prime[0] = off0 * inv_d;
                            d_prime[0] = b0 * inv_d;
                            off_prev = off0;
                        }

                        // Interior layers 1 .. n_layers - 2
                        for (std::ptrdiff_t layer = 1; layer < n_layers - 1; ++layer) {
                            const std::ptrdiff_t lr = layer * n_rows + row;
                            const std::ptrdiff_t idx = layer * plane + rc;
                            const double g_left = has_left
                                ? static_cast<double>(gx[lr * gx_stride + (col - 1)])
                                : 0.0;
                            const double g_right = has_right
                                ? static_cast<double>(gx[lr * gx_stride + col])
                                : 0.0;
                            const double g_up = has_up
                                ? static_cast<double>(gy[layer * gy_layer_stride + (row - 1) * n_cols + col])
                                : 0.0;
                            const double g_dn = has_dn
                                ? static_cast<double>(gy[layer * gy_layer_stride + row * n_cols + col])
                                : 0.0;
                            const double g_prev = static_cast<double>(gz[((layer - 1) * n_rows + row) * n_cols + col]);
                            const double g_next = static_cast<double>(gz[idx]);
                            const double diag_l = static_cast<double>(diag_mass[idx])
                                + g_left + g_right + g_up + g_dn + g_prev + g_next;
                            const double off_next = -g_next;

                            double b_l = static_cast<double>(rhs[idx]);
                            if (!skip_neighbors) {
                                if (has_left) {
                                    b_l += g_left * static_cast<double>(x[idx - 1]);
                                }
                                if (has_right) {
                                    b_l += g_right * static_cast<double>(x[idx + 1]);
                                }
                                if (has_up) {
                                    b_l += g_up * static_cast<double>(x[idx - n_cols]);
                                }
                                if (has_dn) {
                                    b_l += g_dn * static_cast<double>(x[idx + n_cols]);
                                }
                            }

                            const double denom = diag_l - off_prev * c_prime[layer - 1];
                            const double inv_d = (std::fabs(denom) > 1e-30) ? (1.0 / denom) : 0.0;
                            c_prime[layer] = off_next * inv_d;
                            d_prime[layer] = (b_l - off_prev * d_prime[layer - 1]) * inv_d;
                            off_prev = off_next;
                        }

                        // Last layer n_layers - 1
                        double x_val = 0.0;
                        {
                            const std::ptrdiff_t last = n_layers - 1;
                            const std::ptrdiff_t lr = last * n_rows + row;
                            const std::ptrdiff_t idx = last * plane + rc;
                            const double g_left = has_left
                                ? static_cast<double>(gx[lr * gx_stride + (col - 1)])
                                : 0.0;
                            const double g_right = has_right
                                ? static_cast<double>(gx[lr * gx_stride + col])
                                : 0.0;
                            const double g_up = has_up
                                ? static_cast<double>(gy[last * gy_layer_stride + (row - 1) * n_cols + col])
                                : 0.0;
                            const double g_dn = has_dn
                                ? static_cast<double>(gy[last * gy_layer_stride + row * n_cols + col])
                                : 0.0;
                            const double g_prev = static_cast<double>(gz[((last - 1) * n_rows + row) * n_cols + col]);
                            const double diag_l = static_cast<double>(diag_mass[idx])
                                + g_left + g_right + g_up + g_dn + g_prev;

                            double b_l = static_cast<double>(rhs[idx]);
                            if (!skip_neighbors) {
                                if (has_left) {
                                    b_l += g_left * static_cast<double>(x[idx - 1]);
                                }
                                if (has_right) {
                                    b_l += g_right * static_cast<double>(x[idx + 1]);
                                }
                                if (has_up) {
                                    b_l += g_up * static_cast<double>(x[idx - n_cols]);
                                }
                                if (has_dn) {
                                    b_l += g_dn * static_cast<double>(x[idx + n_cols]);
                                }
                            }

                            const double denom = diag_l - off_prev * c_prime[last - 1];
                            x_val = (std::fabs(denom) > 1e-30)
                                ? ((b_l - off_prev * d_prime[last - 1]) / denom)
                                : 0.0;
                            x[idx] = static_cast<float>(x_val);
                        }

                        for (std::ptrdiff_t layer = n_layers - 2; layer >= 0; --layer) {
                            x_val = d_prime[layer] - c_prime[layer] * x_val;
                            x[layer * plane + rc] = static_cast<float>(x_val);
                        }
                    }
                }
            }
        }

        delete[] heap_buf;
    }

    return alloc_failed.load(std::memory_order_relaxed) != 0 ? 1 : 0;
}

THERMALSIM_EXPORT int thermalsim_csr_connected_components(
    int n,
    const std::int32_t* indptr,
    const std::int32_t* indices,
    std::int32_t* labels
) {
    if (n < 0) {
        return -1;
    }
    if (n == 0) {
        return 0;
    }
    if (indptr == nullptr || labels == nullptr) {
        return -1;
    }
    const std::int32_t nnz = indptr[n];
    if (nnz < 0 || (nnz > 0 && indices == nullptr)) {
        return -1;
    }

    ScopedBuffer<std::int32_t> queue_buf;
    if (!queue_buf.reserve_discard(static_cast<std::size_t>(n))) {
        return -1;
    }
    std::int32_t* queue = queue_buf.ptr;

    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
        labels[i] = -1;
    }

    std::int32_t comp_id = 0;
    for (std::ptrdiff_t start = 0; start < static_cast<std::ptrdiff_t>(n); ++start) {
        if (labels[start] != -1) {
            continue;
        }
        labels[start] = comp_id;
        std::ptrdiff_t head = 0;
        std::ptrdiff_t tail = 0;
        queue[tail++] = static_cast<std::int32_t>(start);

        while (head < tail) {
            const std::int32_t u = queue[head++];
            const std::int32_t row_begin = indptr[u];
            const std::int32_t row_end = indptr[u + 1];
            if (row_begin < 0 || row_end < row_begin || row_end > nnz) {
                return -1;
            }
            for (std::int32_t k = row_begin; k < row_end; ++k) {
                const std::int32_t v = indices[k];
                if (v < 0 || v >= n) {
                    return -1;
                }
                if (labels[v] == -1) {
                    labels[v] = comp_id;
                    queue[tail++] = v;
                }
            }
        }
        ++comp_id;
    }

    return static_cast<int>(comp_id);
}

THERMALSIM_EXPORT int thermalsim_csr_spmv_f64(
    int n,
    const std::int32_t* indptr,
    const std::int32_t* indices,
    const double* data,
    const double* x,
    double* y
) {
    if (n < 0) {
        return 0;
    }
    if (n == 0) {
        return 1;
    }
    if (indptr == nullptr || y == nullptr) {
        return 0;
    }
    const std::int32_t nnz = indptr[n];
    if (nnz < 0 || (nnz > 0 && (indices == nullptr || data == nullptr || x == nullptr))) {
        return 0;
    }

#if defined(_OPENMP)
    const std::ptrdiff_t work_est = std::max<std::ptrdiff_t>(n, nnz);
    const int n_threads = choose_num_threads(work_est);
    #pragma omp parallel for schedule(guided, 64) if(n_threads > 1) num_threads(n_threads)
#endif
    for (std::ptrdiff_t row = 0; row < static_cast<std::ptrdiff_t>(n); ++row) {
        const std::int32_t row_begin = indptr[row];
        const std::int32_t row_end = indptr[row + 1];
        double sum = 0.0;
        for (std::int32_t k = row_begin; k < row_end; ++k) {
            sum += data[k] * x[indices[k]];
        }
        y[row] = sum;
    }
    return 1;
}

THERMALSIM_EXPORT int thermalsim_csr_spmv_f32(
    int n,
    const std::int32_t* indptr,
    const std::int32_t* indices,
    const float* data,
    const float* x,
    float* y
) {
    if (n < 0) {
        return 0;
    }
    if (n == 0) {
        return 1;
    }
    if (indptr == nullptr || y == nullptr) {
        return 0;
    }
    const std::int32_t nnz = indptr[n];
    if (nnz < 0 || (nnz > 0 && (indices == nullptr || data == nullptr || x == nullptr))) {
        return 0;
    }

#if defined(_OPENMP)
    const std::ptrdiff_t work_est = std::max<std::ptrdiff_t>(n, nnz);
    const int n_threads = choose_num_threads(work_est);
    #pragma omp parallel for schedule(guided, 64) if(n_threads > 1) num_threads(n_threads)
#endif
    for (std::ptrdiff_t row = 0; row < static_cast<std::ptrdiff_t>(n); ++row) {
        const std::int32_t row_begin = indptr[row];
        const std::int32_t row_end = indptr[row + 1];
        double sum = 0.0;
        for (std::int32_t k = row_begin; k < row_end; ++k) {
            sum += static_cast<double>(data[k]) * static_cast<double>(x[indices[k]]);
        }
        y[row] = static_cast<float>(sum);
    }
    return 1;
}

THERMALSIM_EXPORT int thermalsim_csr_jacobi_smooth_f32(
    int n,
    const std::int32_t* indptr,
    const std::int32_t* indices,
    const float* data,
    const float* omega_inv_diag,
    const float* rhs,
    float* x,
    float* scratch,
    int steps,
    int zero_init
) {
    if (n < 0 || steps < 0) {
        return 0;
    }
    if (n == 0) {
        return 1;
    }
    if (indptr == nullptr || omega_inv_diag == nullptr || rhs == nullptr || x == nullptr || scratch == nullptr) {
        return 0;
    }
    const std::int32_t nnz = indptr[n];
    if (nnz < 0 || (nnz > 0 && (indices == nullptr || data == nullptr))) {
        return 0;
    }

#if defined(_OPENMP)
    const std::ptrdiff_t work_est = std::max<std::ptrdiff_t>(n, nnz);
    const int n_threads = choose_num_threads(work_est);
    #pragma omp parallel if(n_threads > 1) num_threads(n_threads)
#endif
    {
        int remaining = steps;
        if (zero_init != 0) {
            if (remaining == 0) {
#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
                    x[i] = 0.0f;
                }
            } else {
#if defined(_OPENMP)
                #pragma omp for schedule(static)
#endif
                for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
                    x[i] = static_cast<float>(
                        static_cast<double>(omega_inv_diag[i]) * static_cast<double>(rhs[i])
                    );
                }
                remaining -= 1;
            }
        }

        float* src = x;
        float* dst = scratch;
        for (int iter = 0; iter < remaining; ++iter) {
#if defined(_OPENMP)
            #pragma omp for schedule(guided, 64)
#endif
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
                const std::int32_t row_begin = indptr[i];
                const std::int32_t row_end = indptr[i + 1];
                double ax = 0.0;
                for (std::int32_t k = row_begin; k < row_end; ++k) {
                    ax += static_cast<double>(data[k]) * static_cast<double>(src[indices[k]]);
                }
                dst[i] = static_cast<float>(
                    static_cast<double>(src[i])
                    + static_cast<double>(omega_inv_diag[i]) * (static_cast<double>(rhs[i]) - ax)
                );
            }
            float* tmp = src;
            src = dst;
            dst = tmp;
        }

        if (src != x) {
#if defined(_OPENMP)
            #pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
                x[i] = src[i];
            }
        }
    }

    return 1;
}

THERMALSIM_EXPORT int thermalsim_csr_galerkin_coarsen_f32(
    int n_fine,
    int n_coarse,
    const std::int32_t* f_indptr,
    const std::int32_t* f_indices,
    const float* f_data,
    const std::int32_t* agg,
    std::int32_t* c_indptr_out,
    std::int32_t* c_indices_out,
    float* c_data_out,
    int max_nnz
) {
    if (n_fine < 0 || n_coarse < 0 || c_indptr_out == nullptr) {
        return -1;
    }
    if (n_coarse == 0) {
        if (n_fine > 0) {
            return -1;
        }
        c_indptr_out[0] = 0;
        return 0;
    }
    if (n_fine == 0) {
        for (std::ptrdiff_t c = 0; c <= static_cast<std::ptrdiff_t>(n_coarse); ++c) {
            c_indptr_out[c] = 0;
        }
        return 0;
    }
    if (f_indptr == nullptr || agg == nullptr) {
        return -1;
    }
    const std::int32_t f_nnz = f_indptr[n_fine];
    if (f_nnz < 0 || (f_nnz > 0 && (f_indices == nullptr || f_data == nullptr))) {
        return -1;
    }

    const bool count_only = (c_indices_out == nullptr || c_data_out == nullptr);
    if (!count_only && max_nnz < 0) {
        return -1;
    }

    ScopedBuffer<std::int32_t> agg_ptr_buf;
    ScopedBuffer<std::int32_t> agg_write_buf;
    ScopedBuffer<std::int32_t> agg_nodes_buf;
    if (
        !agg_ptr_buf.reserve_discard(static_cast<std::size_t>(n_coarse) + 1)
        || !agg_write_buf.reserve_discard(static_cast<std::size_t>(n_coarse))
        || !agg_nodes_buf.reserve_discard(static_cast<std::size_t>(n_fine))
    ) {
        return -1;
    }
    std::int32_t* agg_ptr = agg_ptr_buf.ptr;
    std::int32_t* agg_write = agg_write_buf.ptr;
    std::int32_t* agg_nodes = agg_nodes_buf.ptr;

    for (std::ptrdiff_t c = 0; c <= static_cast<std::ptrdiff_t>(n_coarse); ++c) {
        agg_ptr[c] = 0;
    }
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_fine); ++i) {
        const std::int32_t c = agg[i];
        if (c < 0 || c >= n_coarse) {
            return -1;
        }
        const std::int32_t rb = f_indptr[i];
        const std::int32_t re = f_indptr[i + 1];
        if (rb < 0 || re < rb || re > f_nnz) {
            return -1;
        }
        agg_ptr[c + 1] += 1;
    }
    for (std::ptrdiff_t c = 1; c <= static_cast<std::ptrdiff_t>(n_coarse); ++c) {
        agg_ptr[c] += agg_ptr[c - 1];
    }
    for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_coarse); ++c) {
        agg_write[c] = agg_ptr[c];
    }
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_fine); ++i) {
        const std::int32_t c = agg[i];
        agg_nodes[agg_write[c]++] = static_cast<std::int32_t>(i);
    }

    std::atomic<int> error_flag{0};

    if (count_only) {
        c_indptr_out[0] = 0;
#if defined(_OPENMP)
        const std::ptrdiff_t work_est = std::max<std::ptrdiff_t>(n_coarse, f_nnz);
        const int n_threads = choose_num_threads(work_est);
        #pragma omp parallel if(n_threads > 1) num_threads(n_threads)
#endif
        {
            ScopedBuffer<std::int32_t> col_buf;
#if defined(_OPENMP)
            #pragma omp for schedule(guided, 64)
#endif
            for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_coarse); ++c) {
                if (error_flag.load(std::memory_order_relaxed) != 0) {
                    continue;
                }
                const std::int32_t g_begin = agg_ptr[c];
                const std::int32_t g_end = agg_ptr[c + 1];
                std::size_t raw_count = 0;
                for (std::int32_t p = g_begin; p < g_end; ++p) {
                    const std::int32_t i = agg_nodes[p];
                    raw_count += static_cast<std::size_t>(f_indptr[i + 1] - f_indptr[i]);
                }
                if (raw_count == 0) {
                    c_indptr_out[c + 1] = 0;
                    continue;
                }
                if (!col_buf.reserve_discard(raw_count)) {
                    error_flag.store(1, std::memory_order_relaxed);
                    continue;
                }
                std::int32_t* cols = col_buf.ptr;
                std::size_t pos = 0;
                for (std::int32_t p = g_begin; p < g_end; ++p) {
                    const std::int32_t i = agg_nodes[p];
                    const std::int32_t rb = f_indptr[i];
                    const std::int32_t re = f_indptr[i + 1];
                    for (std::int32_t k = rb; k < re; ++k) {
                        const std::int32_t j = f_indices[k];
                        if (j < 0 || j >= n_fine) {
                            error_flag.store(1, std::memory_order_relaxed);
                            pos = 0;
                            break;
                        }
                        cols[pos++] = agg[j];
                    }
                    if (error_flag.load(std::memory_order_relaxed) != 0) {
                        break;
                    }
                }
                if (error_flag.load(std::memory_order_relaxed) != 0) {
                    continue;
                }
                std::sort(cols, cols + pos);
                std::int32_t unique_count = 1;
                for (std::size_t k = 1; k < pos; ++k) {
                    if (cols[k] != cols[k - 1]) {
                        ++unique_count;
                    }
                }
                c_indptr_out[c + 1] = unique_count;
            }
        }
        if (error_flag.load(std::memory_order_relaxed) != 0) {
            return -1;
        }
        for (std::ptrdiff_t c = 1; c <= static_cast<std::ptrdiff_t>(n_coarse); ++c) {
            c_indptr_out[c] += c_indptr_out[c - 1];
        }
        return static_cast<int>(c_indptr_out[n_coarse]);
    }

#if defined(_OPENMP)
    const std::ptrdiff_t work_est = std::max<std::ptrdiff_t>(n_coarse, f_nnz);
    const int n_threads = choose_num_threads(work_est);
#else
    const int n_threads = 1;
#endif

    if (n_threads <= 1) {
        ScopedBuffer<CoarsePair> pair_buf;
        std::int32_t write_pos = 0;
        c_indptr_out[0] = 0;

        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_coarse); ++c) {
            const std::int32_t g_begin = agg_ptr[c];
            const std::int32_t g_end = agg_ptr[c + 1];
            std::size_t raw_count = 0;
            for (std::int32_t p = g_begin; p < g_end; ++p) {
                const std::int32_t i = agg_nodes[p];
                raw_count += static_cast<std::size_t>(f_indptr[i + 1] - f_indptr[i]);
            }
            if (raw_count == 0) {
                c_indptr_out[c + 1] = write_pos;
                continue;
            }
            if (!pair_buf.reserve_discard(raw_count)) {
                return -1;
            }
            CoarsePair* pairs = pair_buf.ptr;
            std::size_t pos = 0;
            for (std::int32_t p = g_begin; p < g_end; ++p) {
                const std::int32_t i = agg_nodes[p];
                const std::int32_t rb = f_indptr[i];
                const std::int32_t re = f_indptr[i + 1];
                for (std::int32_t k = rb; k < re; ++k) {
                    const std::int32_t j = f_indices[k];
                    if (j < 0 || j >= n_fine) {
                        return -1;
                    }
                    pairs[pos++] = CoarsePair{agg[j], f_data[k]};
                }
            }
            std::sort(
                pairs,
                pairs + pos,
                [](const CoarsePair& a, const CoarsePair& b) { return a.col < b.col; }
            );
            std::size_t idx = 0;
            while (idx < pos) {
                const std::int32_t col_j = pairs[idx].col;
                double acc = static_cast<double>(pairs[idx].val);
                ++idx;
                while (idx < pos && pairs[idx].col == col_j) {
                    acc += static_cast<double>(pairs[idx].val);
                    ++idx;
                }
                if (write_pos >= max_nnz) {
                    return -1;
                }
                c_indices_out[write_pos] = col_j;
                c_data_out[write_pos] = static_cast<float>(acc);
                ++write_pos;
            }
            c_indptr_out[c + 1] = write_pos;
        }
        return static_cast<int>(write_pos);
    }

#if defined(_OPENMP)
    ScopedBuffer<std::int32_t> thread_nnz;
    ScopedBuffer<std::int32_t> thread_offsets;
    if (
        !thread_nnz.reserve_discard(static_cast<std::size_t>(n_threads))
        || !thread_offsets.reserve_discard(static_cast<std::size_t>(n_threads))
    ) {
        return -1;
    }
    for (int t = 0; t < n_threads; ++t) {
        thread_nnz.ptr[t] = 0;
        thread_offsets.ptr[t] = 0;
    }

    std::int32_t total_nnz = 0;
    int overflow_flag = 0;

    #pragma omp parallel num_threads(n_threads)
    {
        const int tid = omp_get_thread_num();
        const std::ptrdiff_t nc = static_cast<std::ptrdiff_t>(n_coarse);
        const std::ptrdiff_t row_begin = (nc * tid) / n_threads;
        const std::ptrdiff_t row_end = (nc * (tid + 1)) / n_threads;

        ScopedBuffer<CoarsePair> pair_buf;
        ScopedBuffer<std::int32_t> local_indices;
        ScopedBuffer<float> local_data;
        std::size_t local_used = 0;

        const std::size_t initial_est =
            static_cast<std::size_t>(f_nnz / n_threads) + 64;
        if (
            !local_indices.reserve_discard(initial_est)
            || !local_data.reserve_discard(initial_est)
        ) {
            error_flag.store(1, std::memory_order_relaxed);
        }

        for (std::ptrdiff_t c = row_begin; c < row_end; ++c) {
            if (error_flag.load(std::memory_order_relaxed) != 0) {
                break;
            }
            const std::int32_t g_begin = agg_ptr[c];
            const std::int32_t g_end = agg_ptr[c + 1];
            std::size_t raw_count = 0;
            for (std::int32_t p = g_begin; p < g_end; ++p) {
                const std::int32_t i = agg_nodes[p];
                raw_count += static_cast<std::size_t>(f_indptr[i + 1] - f_indptr[i]);
            }
            if (raw_count == 0) {
                c_indptr_out[c + 1] = 0;
                continue;
            }
            if (!pair_buf.reserve_discard(raw_count)) {
                error_flag.store(1, std::memory_order_relaxed);
                break;
            }
            CoarsePair* pairs = pair_buf.ptr;
            std::size_t pos = 0;
            for (std::int32_t p = g_begin; p < g_end; ++p) {
                const std::int32_t i = agg_nodes[p];
                const std::int32_t rb = f_indptr[i];
                const std::int32_t re = f_indptr[i + 1];
                for (std::int32_t k = rb; k < re; ++k) {
                    const std::int32_t j = f_indices[k];
                    if (j < 0 || j >= n_fine) {
                        error_flag.store(1, std::memory_order_relaxed);
                        pos = 0;
                        break;
                    }
                    pairs[pos++] = CoarsePair{agg[j], f_data[k]};
                }
                if (error_flag.load(std::memory_order_relaxed) != 0) {
                    break;
                }
            }
            if (error_flag.load(std::memory_order_relaxed) != 0) {
                break;
            }
            std::sort(
                pairs,
                pairs + pos,
                [](const CoarsePair& a, const CoarsePair& b) { return a.col < b.col; }
            );
            std::int32_t unique_count = 0;
            std::size_t idx = 0;
            while (idx < pos) {
                const std::int32_t col_j = pairs[idx].col;
                double acc = static_cast<double>(pairs[idx].val);
                ++idx;
                while (idx < pos && pairs[idx].col == col_j) {
                    acc += static_cast<double>(pairs[idx].val);
                    ++idx;
                }
                if (
                    !local_indices.ensure_preserve(local_used, local_used + 1)
                    || !local_data.ensure_preserve(local_used, local_used + 1)
                ) {
                    error_flag.store(1, std::memory_order_relaxed);
                    break;
                }
                local_indices.ptr[local_used] = col_j;
                local_data.ptr[local_used] = static_cast<float>(acc);
                ++local_used;
                ++unique_count;
            }
            if (error_flag.load(std::memory_order_relaxed) != 0) {
                break;
            }
            c_indptr_out[c + 1] = unique_count;
        }

        thread_nnz.ptr[tid] = static_cast<std::int32_t>(local_used);

        #pragma omp barrier
        #pragma omp single
        {
            if (error_flag.load(std::memory_order_relaxed) == 0) {
                std::int32_t running = 0;
                for (int t = 0; t < n_threads; ++t) {
                    thread_offsets.ptr[t] = running;
                    running += thread_nnz.ptr[t];
                }
                total_nnz = running;
                if (total_nnz > max_nnz) {
                    overflow_flag = 1;
                } else {
                    c_indptr_out[0] = 0;
                    for (std::ptrdiff_t c = 1; c <= nc; ++c) {
                        c_indptr_out[c] += c_indptr_out[c - 1];
                    }
                }
            }
        }

        if (
            error_flag.load(std::memory_order_relaxed) == 0
            && overflow_flag == 0
            && local_used > 0
        ) {
            const std::int32_t dst_off = thread_offsets.ptr[tid];
            std::memcpy(
                c_indices_out + dst_off,
                local_indices.ptr,
                local_used * sizeof(std::int32_t)
            );
            std::memcpy(
                c_data_out + dst_off,
                local_data.ptr,
                local_used * sizeof(float)
            );
        }
    }

    if (error_flag.load(std::memory_order_relaxed) != 0 || overflow_flag != 0) {
        return -1;
    }
    return static_cast<int>(total_nnz);
#endif
}

// Each strip has a private dictionary. Compare all bits after a hash match:
// neither conductances nor boundary conditions are rounded for compression.
THERMALSIM_EXPORT int thermalsim_index_columns(int n, int layers, const double* rows,
                                            uint32_t* codes, double* table) {
    const size_t width = size_t(layers)*10;
    if (n <= 0 || layers < 1 || layers > 64 || !rows || !codes || !table) return -1;
    size_t size = 2;
    while (size < 2 * size_t(n)) size *= 2;
    auto* slots = new(std::nothrow) uint32_t[size]();
    if (!slots) return -1;
    int count = 0;
    for (int i = 0; i < n; ++i) {
        const double* row = rows + size_t(i)*width;
        uint64_t hash = 14695981039346656037ULL;
        for (size_t j = 0; j < width; ++j) {
            uint64_t word;
            std::memcpy(&word, row+j, sizeof(word));
            hash = (hash ^ word ^ (word >> 32)) * 1099511628211ULL;
        }
        size_t pos = (hash ^ (hash >> 29)) & (size-1);
        while (slots[pos] && std::memcmp(row, table + size_t(slots[pos]-1)*width,
                                         width*sizeof(double)) != 0)
            pos = (pos+1) & (size-1);
        if (!slots[pos]) {
            std::memcpy(table + size_t(count)*width, row, width*sizeof(double));
            slots[pos] = ++count;
        }
        codes[i] = slots[pos]-1;
    }
    delete[] slots;
    return count;
}

namespace {
// g = west, east, north, south, above, below, boundary, heat capacity.
// Missing edges have zero conductance, including across cutouts.
template<typename T>
inline double indexed_flux(const double* g, double scale, const T* x,
                           int cols, int plane) {
    const double t = *x;
    double y = (g[6]+scale*g[7])*t;
    if (g[0]) y += g[0]*(t-x[-1]);
    if (g[1]) y += g[1]*(t-x[1]);
    if (g[2]) y += g[2]*(t-x[-cols]);
    if (g[3]) y += g[3]*(t-x[cols]);
    if (g[4]) y += g[4]*(t-x[-plane]);
    if (g[5]) y += g[5]*(t-x[plane]);
    return y;
}
}

THERMALSIM_EXPORT double thermalsim_indexed_apply(
    int layers, int rows, int cols, const uint32_t* ids, const double* table,
    double scale, const double* x, double* out) {
    const int plane = rows*cols;
    double sum = 0;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(choose_num_threads(layers*plane)) reduction(+:sum)
#endif
    for (int line=0; line<layers*rows; ++line) {
        const int layer = line/rows;
        const uint32_t* row = ids + (line%rows)*cols;
        for (int c=0; c<cols; ++c) {
            const int i = line*cols+c;
            const double* g = table+(size_t(row[c])*layers+layer)*8;
            out[i] = indexed_flux(g, scale, x+i, cols, plane);
            sum += out[i]*x[i];
        }
    }
    return sum;
}

THERMALSIM_EXPORT void thermalsim_indexed_restrict(
    int layers, int rows, int cols, const uint32_t* ids, const double* table,
    double scale, const float* rhs, const float* x, float* coarse) {
    const int plane = rows*cols, cr = (rows+1)/2, cc = (cols+1)/2;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(choose_num_threads(layers*plane))
#endif
    for (int line=0; line<layers*cr; ++line) {
        const int row = 2*(line%cr);
        for (int col=0; col<cols; col+=2) {
            double sum = 0;
            for (int r=row; r<std::min(row+2,rows); ++r)
                for (int c=col; c<std::min(col+2,cols); ++c) {
                    const int i = (line/cr)*plane + r*cols+c;
                    const double* g = table+(size_t(ids[r*cols+c])*layers+line/cr)*8;
                    sum += rhs[i]-indexed_flux(g,scale,x+i,cols,plane);
                }
            coarse[line*cc+col/2] = static_cast<float>(sum);
        }
    }
}

// Block red-black Gauss-Seidel. Solve each vertical line by tridiagonal
// elimination. The barrier between colours makes neighbour reads race-free.
THERMALSIM_EXPORT void thermalsim_indexed_smooth(
    int layers, int rows, int cols, const uint32_t* ids, const double* table,
    double /*scale*/, const double* factors, const float* rhs, float* x, int steps, int zero, int reverse) {
    if (layers < 1 || layers > 64) return;
    const int plane = rows*cols;
#if defined(_OPENMP)
#pragma omp parallel num_threads(choose_num_threads(layers*plane))
#endif
    {
        double value[64];
        for (int step=0; step<steps; ++step) {
            for (int pass=0; pass<2; ++pass) {
                const int colour = reverse ? 1-pass : pass;
                const bool skip = zero && !step && !pass;
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (int r=0; r<rows; ++r) {
                    for (int c=(r+colour)&1; c<cols; c+=2) {
                        const int pos = r*cols+c;
                        const size_t base = size_t(ids[pos])*layers;
                        const double* factor = factors+base*2;
                        for (int l=0; l<layers; ++l) {
                            const int i = l*plane+pos;
                            const double* g = table+(base+l)*8;
                            double b = rhs[i];
                            if (!skip) {
                                if (g[0]) b += g[0]*x[i-1];
                                if (g[1]) b += g[1]*x[i+1];
                                if (g[2]) b += g[2]*x[i-cols];
                                if (g[3]) b += g[3]*x[i+cols];
                            }
                            if (l) b += g[4]*value[l-1];
                            value[l] = b*factor[2*l];
                        }
                        double v = 0;
                        for (int l=layers-1; l>=0; --l) {
                            v = value[l]+factor[2*l+1]*v;
                            x[l*plane+pos] = static_cast<float>(v);
                        }
                    }
                }
            }
        }
    }
}

// Use the V-cycle's float workspace directly. Accumulation and the search
// direction stay in double precision. A zero previous product starts PCG.
THERMALSIM_EXPORT double thermalsim_pcg_direction_f32(
    std::int64_t n, const float* correction, const double* residual,
    double* direction, double previous) {
    double product = 0.0;
#if defined(_OPENMP)
    const int nt = choose_vec_num_threads(n);
    #pragma omp parallel if(nt > 1) num_threads(nt)
#endif
    {
#if defined(_OPENMP)
        #pragma omp for schedule(static) reduction(+:product)
#endif
        for (std::int64_t i = 0; i < n; ++i)
            product += residual[i] * static_cast<double>(correction[i]);

        // The implicit barrier above completes the reduction before beta is read.
        if (previous == 0.0) {
#if defined(_OPENMP)
            #pragma omp for schedule(static)
#endif
            for (std::int64_t i = 0; i < n; ++i)
                direction[i] = correction[i];
        } else {
            const double beta = product / previous;
#if defined(_OPENMP)
            #pragma omp for schedule(static)
#endif
            for (std::int64_t i = 0; i < n; ++i)
                direction[i] = static_cast<double>(correction[i]) + beta * direction[i];
        }
    }
    return product;
}

// Rasterize one ring at the given cell centres. The half-open y interval
// counts vertices only once. Both ends of each horizontal span are included.
THERMALSIM_EXPORT int thermalsim_fill_polygon(
    int rows, int cols, const double* xs, const double* ys,
    int count, const double* points, uint8_t* mask, int value) {
    if (rows <= 0 || cols <= 0 || count < 3 || !xs || !ys || !points || !mask)
        return 1;
    struct Edge { double x, y, dx, dy, low, high; };
    try {
        std::vector<Edge> edges;
        edges.reserve(count);
        for (int i = 0; i < count; ++i) {
            const double* a = points + size_t(i)*2;
            const double* b = (i+1 == count) ? points : a+2;
            if (a[1] == b[1]) continue;
            const double low = std::min(a[1], b[1]);
            const double high = std::max(a[1], b[1]);
            if (low <= ys[rows-1] && high > ys[0])
                edges.push_back({a[0], a[1], b[0]-a[0], b[1]-a[1], low, high});
        }
        std::sort(edges.begin(), edges.end(),
                  [](const Edge& a, const Edge& b) { return a.low < b.low; });
        std::vector<const Edge*> active;
        std::vector<double> crossings;
        active.reserve(edges.size());
        crossings.reserve(edges.size());
        size_t next = 0;
        for (int r = 0; r < rows; ++r) {
            const double y = ys[r];
            while (next < edges.size() && edges[next].low <= y)
                active.push_back(&edges[next++]);
            crossings.clear();
            size_t kept = 0;
            for (const Edge* edge : active) {
                if (y >= edge->high) continue;
                active[kept++] = edge;
                crossings.push_back(edge->x + (y-edge->y)*edge->dx/edge->dy);
            }
            active.resize(kept);
            std::sort(crossings.begin(), crossings.end());
            auto* row = mask + size_t(r)*cols;
            for (size_t j = 1; j < crossings.size(); j += 2) {
                const auto* lo = std::lower_bound(xs, xs+cols, crossings[j-1]);
                const auto* hi = std::upper_bound(lo, xs+cols, crossings[j]);
                std::fill(row+(lo-xs), row+(hi-xs), static_cast<uint8_t>(value));
            }
        }
        return 0;
    } catch (const std::bad_alloc&) {
        return 1;
    }
}
