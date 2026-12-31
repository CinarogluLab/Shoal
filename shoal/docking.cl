// OpenCL kernels for receptor grids, pose relaxation, ranking, and filtering.
// The Python engine supplies packed arrays and builds scoring variants.
//
// Double-sided ligand pair lists let a lane compute the complete gradient of
// its atom without atomics. The energy counts half of each intraligand term.
#define WIDTH 32
#define TILE 5
#define TILE_LANES 128
#define MAX_ATOMS 128
#define MAX_TORSIONS 32
#define MAX_PARAMETERS (6 + MAX_TORSIONS)
#if defined(SHOAL_CL_RIGID) && MAX_ATOMS == 48
#define SHOAL_CL_PROJECTION
#endif
// Only the 32-atom, eight-torsion throughput specialization reuses
// intramolecular gradients. Its one-atom lanes retain a private vector.
#if defined(SHOAL_CL_THROUGHPUT) && MAX_ATOMS == WIDTH && MAX_TORSIONS == 8
#define SHOAL_CL_REUSE
#endif
#ifdef SHOAL_LIN_F9
#define CUTOFF2 144.0f
#else
#define CUTOFF2 64.0f
#endif
#define RANK_BLOCK 1024
#define RANK_LANES 256
#define BLOCKED_WORDS 20

#if defined(SHOAL_AD4) || defined(SHOAL_DKOES_SCORING)
#define SHOAL_CHARGES
#endif

#if defined(SHOAL_VINA_XB) || defined(SHOAL_VINASH) || defined(SHOAL_VINA_XBSH)
#define SHOAL_XBSH
#endif

#if defined(SHOAL_VINA_CARB) || defined(SHOAL_GLYCOTORCH)
#define SHOAL_CHI
#endif

#if defined(SHOAL_VINARDO) || defined(SHOAL_VINARDO_SMINA)
constant float RADII[] = {
    2.0f, 2.0f, 1.7f, 1.7f, 1.7f, 1.7f, 1.6f, 1.6f, 1.6f, 1.6f,
    2.0f, 2.1f, 1.5f, 1.8f, 2.0f, 2.2f, 1.2f
#ifdef SHOAL_VINARDO_SMINA
    , 1.9f, 2.0f
#endif
};
#else
constant float RADII[] = {
    1.9f, 1.9f, 1.8f, 1.8f, 1.8f, 1.8f, 1.7f, 1.7f, 1.7f, 1.7f,
    2.0f, 2.1f, 1.5f, 1.8f, 2.0f, 2.2f, 1.2f
#ifdef SHOAL_DKOES_SCORING
    , 1.9f, 1.2f, 1.2f, 1.2f, 1.2f, 1.2f
#endif
#ifdef SHOAL_LIN_F9
    , 2.0f, 3.2f, 3.3f, 2.8f, 3.4f
#endif
};
#endif

#ifndef VINA_GAUSS1
#ifdef SHOAL_MVINA
#define VINA_GAUSS1 -0.049811f
#define VINA_GAUSS2 -0.007218f
#define VINA_REPULSION 0.756221f
#define VINA_HYDROPHOBIC -0.028055f
#define VINA_HBOND -0.352463f
#else
#define VINA_GAUSS1 -0.035579f
#define VINA_GAUSS2 -0.005156f
#define VINA_REPULSION 0.840245f
#define VINA_HYDROPHOBIC -0.035069f
#define VINA_HBOND -0.587439f
#endif
#endif

// Identify atom types eligible for the hydrophobic contact term.
inline int hydrophobic(int t) {
#ifdef SHOAL_VINARDO_SMINA
    if (t == 17 || t == 18) return 1;
#endif
    return t == 0 || (t >= 12 && t <= 15);
}
// Identify hydrogen-bond donors, including the metal donor type.
inline int donor(int t) {
#ifdef SHOAL_DKOES_SCORING
    if (t >= 18) return 1;
#endif
    return t == 3 || t == 5 || t == 7 || t == 9 || t == 16;
}
// Identify atom types eligible to accept a hydrogen bond.
inline int acceptor(int t) {
    return t == 4 || t == 5 || t == 8 || t == 9;
}
#ifdef SHOAL_LIN_F9
inline int linf9_acceptor(int t, int inter) {
    return acceptor(t) || (inter && t == 17);
}
inline int linf9_metal(int t) {
    return t >= 18 && t <= 21;
}
inline int linf9_polar(int t) {
    return (t >= 2 && t <= 10) || t == 17;
}
inline float2 linf9_contact(float r, int t1, int t2, int inter) {
    float d = r - RADII[t1] - RADII[t2];
    float d61 = d - 2.5f;
    float d62 = d - 5.0f;
    float g61 = -0.000896f * native_exp(-4.0f * d61 * d61);
    float g62 = -0.006915f * native_exp(-4.0f * d62 * d62);
    float2 result = (float2)(
        g61 + g62,
        -8.0f * d61 * g61 - 8.0f * d62 * g62
    );
    if (r < 8.0f) {
        float overlap = fmin(d, 0.0f);
        float g1 = -0.032879f * native_exp(-4.0f * d * d);
        result.x += g1 + 0.244318f * overlap * overlap;
        result.y += -8.0f * d * g1 + 0.488636f * overlap;
        if (hydrophobic(t1) && hydrophobic(t2)) {
            result.x += -0.007459f * clamp(1.5f - d, 0.0f, 1.0f);
            if (d > 0.5f && d < 1.5f) result.y += 0.007459f;
        }
        if ((donor(t1) && linf9_acceptor(t2, inter)) || (donor(t2) && linf9_acceptor(t1, inter))) {
            result.x += -0.170027f * clamp(d / -0.7f, 0.0f, 1.0f);
            if (d > -0.7f && d < 0.0f) result.y += -0.170027f / -0.7f;
        }
        if (inter && ((linf9_metal(t1) && linf9_polar(t2)) || (linf9_metal(t2) && linf9_polar(t1)))) {
            const float mbond_good = -2.7f, mbond_bad = -1.3f, mbond_span = 1.4f;
            result.x += -3.356f * clamp((mbond_bad - d) / mbond_span, 0.0f, 1.0f);
            if (d > mbond_good && d < mbond_bad) result.y += 3.356f / mbond_span;
        }
    }
    return result;
}
#endif

// Evaluate the active empirical contact function.
// The returned pair contains the weighted energy and its radial derivative.
inline float2 contact(float r, int t1, int t2) {
#ifdef SHOAL_LIN_F9
    return linf9_contact(r, t1, t2, 1);
#else
    float d = r - RADII[t1] - RADII[t2];
#if defined(SHOAL_DKOES_SCORING) || defined(SHOAL_DKOES_FAST)
#ifdef SHOAL_DKOES_FAST
    const float vdw_weight = 0.008962f, hbond_weight = 0.387739f;
#else
    const float vdw_weight = 0.009900f, hbond_weight = -0.153055f;
#endif
    const float hbond_good = -0.7f;
    float ratio = (RADII[t1] + RADII[t2]) / fmax(r, 1e-6f);
    float ratio2 = ratio * ratio, ratio4 = ratio2 * ratio2;
    float vdw = ratio4 * (ratio4 - 2.0f);
    float2 result = (float2)(vdw_weight * fmin(vdw, 100.0f), 0.0f);
    if (vdw < 100.0f)
        result.y = 8.0f * vdw_weight * ratio4 * (1.0f - ratio4) / r;
#else
    float overlap = fmin(d, 0.0f);
#if defined(SHOAL_VINARDO) || defined(SHOAL_VINARDO_SMINA)
    float g1 = -0.045f * native_exp(-1.5625f * d * d);
    float2 result = (float2)(
        g1 + 0.8f * overlap * overlap,
        -3.125f * d * g1 + 1.6f * overlap
    );
    const float hydrophobic_good = 0.0f, hydrophobic_bad = 2.5f;
    const float hydrophobic_weight = -0.035f;
    const float hbond_good = -0.6f, hbond_weight = -0.6f;
#else
    float far = d - 3.0f;
    float g1 = VINA_GAUSS1 * native_exp(-4.0f * d * d);
    float g2 = VINA_GAUSS2 * native_exp(-0.25f * far * far);
    float2 result = (float2)(
        g1 + g2 + VINA_REPULSION * overlap * overlap,
        -8.0f * d * g1 - 0.5f * far * g2 + (2.0f * VINA_REPULSION) * overlap
    );
    const float hydrophobic_good = 0.5f, hydrophobic_bad = 1.5f;
    const float hydrophobic_weight = VINA_HYDROPHOBIC;
    const float hbond_good = -0.7f, hbond_weight = VINA_HBOND;
#endif
    if (hydrophobic(t1) && hydrophobic(t2)) {
        float span = hydrophobic_bad - hydrophobic_good;
        result.x += hydrophobic_weight * clamp((hydrophobic_bad - d) / span, 0.0f, 1.0f);
        if (d > hydrophobic_good && d < hydrophobic_bad) result.y -= hydrophobic_weight / span;
    }
#endif
    if ((donor(t1) && acceptor(t2)) || (donor(t2) && acceptor(t1))) {
        result.x += hbond_weight * clamp(d / hbond_good, 0.0f, 1.0f);
        if (d > hbond_good && d < 0.0f) result.y += hbond_weight / hbond_good;
    }
    return result;
#endif
}

#if defined(SHOAL_CUDA_PIPELINE) && MAX_ATOMS <= WIDTH
#define SHOAL_PAIR_MASKS
#elif defined(SHOAL_PACKED_CONTACTS) && MAX_ATOMS == 48
#define SHOAL_WIDE_MASKS
#endif
#if defined(SHOAL_PAIR_MASKS) || defined(SHOAL_PACKED_CONTACTS) || defined(SHOAL_WIDE_STREAM)
// Rigid Vina can pack radii and contact flags in advance. Keep the
// arithmetic order used by contact().
inline float2 pair_meta(float r, float ri, float rj, int hyd, int hb) {
    float d = r - ri - rj;
    float overlap = fmin(d, 0.0f);
    float far = d - 3.0f;
    float g1 = VINA_GAUSS1 * native_exp(-4.0f * d * d);
    float g2 = VINA_GAUSS2 * native_exp(-0.25f * far * far);
    float2 result = (float2)(
        g1 + g2 + VINA_REPULSION * overlap * overlap,
        -8.0f * d * g1 - 0.5f * far * g2 + (2.0f * VINA_REPULSION) * overlap
    );
    const float hydrophobic_good = 0.5f, hydrophobic_bad = 1.5f;
    const float hydrophobic_weight = VINA_HYDROPHOBIC;
    const float hbond_good = -0.7f, hbond_weight = VINA_HBOND;
    if (hyd && d < hydrophobic_bad) {
        float span = hydrophobic_bad - hydrophobic_good;
        result.x += hydrophobic_weight * clamp((hydrophobic_bad - d) / span, 0.0f, 1.0f);
        if (d > hydrophobic_good && d < hydrophobic_bad) result.y -= hydrophobic_weight / span;
    }
    if (hb && d < 0.0f) {
        result.x += hbond_weight * clamp(d / hbond_good, 0.0f, 1.0f);
        if (d > hbond_good && d < 0.0f) result.y += hbond_weight / hbond_good;
    }
    return result;
}
#endif

#ifdef SHOAL_DKOES_SCORING
#define DKOES_CHARGE_MAP 23

// smina solvation parameter and volume. The final entries distinguish
// aromatic carbon and each of the metals packed by the host.
constant float2 DKOES_SOLVATION[DKOES_CHARGE_MAP] = {
    (float2)(-0.00143f, 33.51030f), (float2)(-0.00143f, 33.51030f),
    (float2)(-0.00162f, 22.44930f), (float2)(-0.00162f, 22.44930f),
    (float2)(-0.00162f, 22.44930f), (float2)(-0.00162f, 22.44930f),
    (float2)(-0.00251f, 17.15730f), (float2)(-0.00251f, 17.15730f),
    (float2)(-0.00251f, 17.15730f), (float2)(-0.00251f, 17.15730f),
    (float2)(-0.00214f, 33.51030f), (float2)(-0.00110f, 38.79240f),
    (float2)(-0.00110f, 15.44800f), (float2)(-0.00110f, 35.82350f),
    (float2)(-0.00110f, 42.56610f), (float2)(-0.00110f, 55.05850f),
    (float2)(-0.00110f, 22.44930f), (float2)(-0.00052f, 33.51030f),
    (float2)(-0.00110f,  1.56000f), (float2)(-0.00110f,  2.14000f),
    (float2)(-0.00110f,  1.70000f), (float2)(-0.00110f,  2.77000f),
    (float2)(-0.00110f,  1.84000f)
};

// Evaluate the distance factor shared by the dkoes solvation terms.
inline float dkoes_distance_factor(float r2) {
    return 0.048934f * native_exp(-r2 / (7.2f * 7.2f));
}

// Evaluate the dkoes solvation energy and radial derivative for a pair.
inline float2 dkoes_solvation(float r, int t1, int t2, float q1, float q2) {
    float2 a = DKOES_SOLVATION[t1], b = DKOES_SOLVATION[t2];
    float energy = ((a.x + 0.01097f * fabs(q1)) * b.y +
                    (b.x + 0.01097f * fabs(q2)) * a.y) * dkoes_distance_factor(r * r);
    return (float2)(energy, -2.0f * r * energy / (7.2f * 7.2f));
}
#endif

#ifdef SHOAL_AD4
#define INTRA_CUTOFF2 (20.48f * 20.48f)
#define AD4_ELECTROSTATIC 20
#define AD4_DESOLVATION 21

// AutoDock4 radius, well depth, hydrogen-bond depth and radius, solvation,
// and volume. Order matches the AD4 map types on the host.
constant float8 AD4_PARAMETERS[20] = {
    (float8)(2.000f, 0.150f,  0.0f, 0.0f, -0.00143f, 33.51030f, 0, 0), // C
    (float8)(2.000f, 0.150f,  0.0f, 0.0f, -0.00052f, 33.51030f, 0, 0), // A
    (float8)(1.750f, 0.160f,  0.0f, 0.0f, -0.00162f, 22.44930f, 0, 0), // N
    (float8)(1.600f, 0.200f,  0.0f, 0.0f, -0.00251f, 17.15730f, 0, 0), // O
    (float8)(2.100f, 0.200f,  0.0f, 0.0f, -0.00110f, 38.79240f, 0, 0), // P
    (float8)(2.000f, 0.200f,  0.0f, 0.0f, -0.00214f, 33.51030f, 0, 0), // S
    (float8)(1.000f, 0.020f,  0.0f, 0.0f,  0.00051f,  0.00000f, 0, 0), // H
    (float8)(1.545f, 0.080f,  0.0f, 0.0f, -0.00110f, 15.44800f, 0, 0), // F
    (float8)(2.360f, 0.550f,  0.0f, 0.0f, -0.00110f, 55.05850f, 0, 0), // I
    (float8)(1.750f, 0.160f, -5.0f, 1.9f, -0.00162f, 22.44930f, 0, 0), // NA
    (float8)(1.600f, 0.200f, -5.0f, 1.9f, -0.00251f, 17.15730f, 0, 0), // OA
    (float8)(2.000f, 0.200f, -1.0f, 2.5f, -0.00214f, 33.51030f, 0, 0), // SA
    (float8)(1.000f, 0.020f,  1.0f, 0.0f,  0.00051f,  0.00000f, 0, 0), // HD
    (float8)(0.650f, 0.875f,  0.0f, 0.0f, -0.00110f,  1.56000f, 0, 0), // Mg
    (float8)(0.650f, 0.875f,  0.0f, 0.0f, -0.00110f,  2.14000f, 0, 0), // Mn
    (float8)(0.740f, 0.550f,  0.0f, 0.0f, -0.00110f,  1.70000f, 0, 0), // Zn
    (float8)(0.990f, 0.550f,  0.0f, 0.0f, -0.00110f,  2.77000f, 0, 0), // Ca
    (float8)(0.650f, 0.010f,  0.0f, 0.0f, -0.00110f,  1.84000f, 0, 0), // Fe
    (float8)(2.045f, 0.276f,  0.0f, 0.0f, -0.00110f, 35.82350f, 0, 0), // Cl
    (float8)(2.165f, 0.389f,  0.0f, 0.0f, -0.00110f, 42.56610f, 0, 0)  // Br
};

// Evaluate direct AutoDock4 pair energy and its radial derivative.
inline float2 ad4_contact(float r, int t1, int t2, float q1, float q2) {
    float8 a = AD4_PARAMETERS[t1], b = AD4_PARAMETERS[t2];
    const float sigma2 = 3.6f * 3.6f;
    float solv = (a.s4 + 0.01097f * fabs(q1)) * b.s5 +
                 (b.s4 + 0.01097f * fabs(q2)) * a.s5;
    solv *= 0.1322f * native_exp(-0.5f * r * r / sigma2);

    const float diel_scale = 86.9525f;
    const float diel_decay = diel_scale * 0.003627f;
    float exp_term = 7.7839f * native_exp(-diel_decay * r);
    float fraction = 1.0f / (1.0f + exp_term);
    float dielectric = -8.5525f + diel_scale * fraction;
    float inverse = 1.0f / (r * dielectric);
    float charge = 0.1406f * 332.0f * q1 * q2;
    float2 result = (float2)(solv + charge * fmin(inverse, 100.0f), -r * solv / sigma2);
    if (inverse < 100.0f) {
        float diel_gradient = diel_scale * diel_decay * exp_term * fraction * fraction;
        result.y -= charge * inverse * inverse * (dielectric + r * diel_gradient);
    }

    if (r * r < CUTOFF2) {
        float hb = -a.s2 * b.s2;
        float optimal = hb > 0.0f ? a.s3 + b.s3 : a.s0 + b.s0;
        float shifted = r + clamp(optimal - r, -0.25f, 0.25f);
        float ratio2 = (optimal / shifted) * (optimal / shifted);
        float ratio6 = ratio2 * ratio2 * ratio2;
        float ratio12 = ratio6 * ratio6;
        float repulsive, attractive, power, weight;
        if (hb > 0.0f) {
            repulsive = 5.0f * hb * ratio12;
            attractive = 6.0f * hb * ratio6 * ratio2 * ratio2;
            power = 10.0f;
            weight = 0.1209f;
        } else {
            float depth = sqrt(a.s1 * b.s1);
            repulsive = depth * ratio12;
            attractive = 2.0f * depth * ratio6;
            power = 6.0f;
            weight = 0.1662f;
        }
        float energy = repulsive - attractive;
        result.x += weight * fmin(100000.0f, energy);
        if (energy < 100000.0f && fabs(r - optimal) > 0.25f)
            result.y += weight * (power * attractive - 12.0f * repulsive) / shifted;
    }
    return result;
}
#else
#define INTRA_CUTOFF2 CUTOFF2
#endif

// Flatten a grid coordinate with X as the fastest-moving index.
inline int index3(int3 p, int3 n) {
    return p.x + n.x * (p.y + n.y * p.z);
}

// Recover X, Y, and Z indices from a flattened grid index.
inline int3 point3(int i, int3 n) {
    return (int3)(i % n.x, (i / n.x) % n.y, i / (n.x * n.y));
}

#ifdef SHOAL_XBSH
// Directional halogen-bond (VinaXB) and sulfur sigma-hole (VinaSH) evaluator.
// Evaluates pair energy and analytic gradients w.r.t. u = X - C and w = X - A.
inline int xbsh_kind_enabled(int kind) {
#ifdef SHOAL_VINA_XB
    return kind >= 0 && kind <= 2;
#elif defined(SHOAL_VINASH)
    return kind == 3;
#else
    return kind >= 0 && kind <= 3;
#endif
}

inline float xbsh_angle_and_grad(float3 u, float3 w, float3 *dth_du, float3 *dth_dw) {
    const float deg = 57.29577951308232f;
    float nu2 = dot(u, u), nw2 = dot(w, w);
    float nu = sqrt(fmax(nu2, 1e-12f)), nw = sqrt(fmax(nw2, 1e-12f));
    float inv_prod = 1.0f / (nu * nw);
    float3 cr = cross(u, w);
    float sin_norm = sqrt(dot(cr, cr));
    float cos_num = dot(u, w);
    float theta = atan2(sin_norm, cos_num) * deg;
    float s = sin_norm * inv_prod;
    float c = clamp(cos_num * inv_prod, -1.0f, 1.0f);
    if (s < 1e-6f) {
        *dth_du = (float3)(0);
        *dth_dw = (float3)(0);
    } else {
        float scale = -deg / s;
        *dth_du = scale * (w * inv_prod - u * (c / fmax(nu2, 1e-12f)));
        *dth_dw = scale * (u * inv_prod - w * (c / fmax(nw2, 1e-12f)));
    }
    return theta;
}

inline int xbsh_factors(int kind, float theta, float d,
                        float *f_out, float *df_out, float *D_out, float *dD_out, float *wt_out) {
    float f, df, good, wt;
    if (kind == 3) {
        if (theta <= 140.0f) return 0;
        if (theta < 165.0f) {
            f = (theta - 140.0f) / 25.0f;
            df = 1.0f / 25.0f;
        } else {
            f = 1.0f;
            df = 0.0f;
        }
        good = -0.2f;
        wt = -0.32f;
    } else {
        float a, b, v, tmin, g0, g1, g2;
        if (kind == 0) {
            a = 0.14f; b = -0.016f; v = 2.46f; tmin = 140.0f;
            g0 = -0.25f; g1 = -0.15f; g2 = -0.15f; wt = -0.265f;
        } else if (kind == 1) {
            a = 0.23f; b = 0.15f; v = 2.42f; tmin = 120.0f;
            g0 = -0.45f; g1 = -0.35f; g2 = -0.25f; wt = -0.32f;
        } else {
            a = 0.46f; b = 0.29f; v = 2.23f; tmin = 120.0f;
            g0 = -0.55f; g1 = -0.45f; g2 = -0.35f; wt = -0.40f;
        }
        if (theta < tmin) return 0;
        float kk = v * 0.017453292519943295f;
        float angle = kk * (180.0f - theta);
        float inv_ab = 1.0f / (a + b);
        f = (a * cos(angle) + b) * inv_ab;
        if (f <= 0.0f) return 0;
        df = a * kk * sin(angle) * inv_ab;
        good = theta > 165.0f ? g0 : (theta > 150.0f ? g1 : g2);
    }
    if (d > good) {
        *D_out = d / good;
        *dD_out = 1.0f / good;
    } else {
        *D_out = 1.0f;
        *dD_out = 0.0f;
    }
    *f_out = f;
    *df_out = df;
    *wt_out = wt;
    return 1;
}

// Gather directional XB/SH energy and Cartesian gradient for ligand atom i.
// Energy is counted once per pair (on the ligand donor for lig->rec pairs,
// and on the ligand acceptor for rec->lig pairs), never on reference carbons.
inline float4 xbsh_atom_gradient(
    int i, int ligand_atoms, local const float4 *positions, global const int *sites,
    global const float4 *receptor, global const int *receptor_sites,
    global const int *tile_offsets, global const int *tile_atoms,
    float4 origin, float inverse_spacing, int4 dims, int4 tiles
) {
    float4 result = (float4)(0);
    float3 lower = origin.xyz;
    float3 upper = lower + convert_float3(dims.xyz - 1) / inverse_spacing;
    int donor_kind = sites[4 * i];
    int acc_flag = sites[4 * i + 1];

    // 1. Ligand atom i as donor, interacting with receptor acceptors in its tile.
    if (xbsh_kind_enabled(donor_kind)) {
        float4 px4 = positions[i];
        float3 px = px4.xyz;
        float r_d = RADII[(int)px4.w];
        int ref0 = sites[4 * i + 2], ref1 = sites[4 * i + 3];
        float3 boundary = clamp(px, lower, upper);
        int3 cell = min(convert_int3((boundary - lower) * (inverse_spacing / TILE)),
                        tiles.xyz - 1);
        int tile = index3(cell, tiles.xyz);
        for (int j = tile_offsets[tile]; j < tile_offsets[tile + 1]; ++j) {
            int rec_idx = tile_atoms[j];
            if (receptor_sites[4 * rec_idx + 1] <= 0) continue;
            float4 pa4 = receptor[rec_idx];
            float3 wv = px - pa4.xyz;
            float r2 = dot(wv, wv);
            if (r2 >= 64.0f) continue;
            float r = sqrt(fmax(r2, 1e-12f));
            float d = r - (r_d + RADII[(int)pa4.w]);
            if (d >= 0.0f) continue;
            float theta = -1.0f;
            float3 du = (float3)(0), dw = (float3)(0);
            if (ref0 >= 0) {
                float3 tu, tw;
                float th = xbsh_angle_and_grad(px - positions[ref0].xyz, wv, &tu, &tw);
                if (th > theta) { theta = th; du = tu; dw = tw; }
            }
            if (ref1 >= 0) {
                float3 tu, tw;
                float th = xbsh_angle_and_grad(px - positions[ref1].xyz, wv, &tu, &tw);
                if (th > theta) { theta = th; du = tu; dw = tw; }
            }
            float f, df, D, dD, wt;
            if (!xbsh_factors(donor_kind, theta, d, &f, &df, &D, &dD, &wt)) continue;
            float dEr = wt * dD * f, dEt = wt * D * df;
            result += (float4)(wv * (dEr / r) + (du + dw) * dEt, wt * D * f);
        }
    }

    // 2. Ligand atom i as acceptor, interacting with receptor donors in its tile.
    if (acc_flag > 0) {
        float4 pa4 = positions[i];
        float3 pa = pa4.xyz;
        float r_a = RADII[(int)pa4.w];
        float3 boundary = clamp(pa, lower, upper);
        int3 cell = min(convert_int3((boundary - lower) * (inverse_spacing / TILE)),
                        tiles.xyz - 1);
        int tile = index3(cell, tiles.xyz);
        for (int j = tile_offsets[tile]; j < tile_offsets[tile + 1]; ++j) {
            int rec_idx = tile_atoms[j];
            int rec_kind = receptor_sites[4 * rec_idx];
            if (!xbsh_kind_enabled(rec_kind)) continue;
            if (rec_kind == 3 && acc_flag == 2) continue; // S...S: ligand S is donor
            float4 px4 = receptor[rec_idx];
            float3 wv = px4.xyz - pa;
            float r2 = dot(wv, wv);
            if (r2 >= 64.0f) continue;
            float r = sqrt(fmax(r2, 1e-12f));
            float d = r - (RADII[(int)px4.w] + r_a);
            if (d >= 0.0f) continue;
            int r0 = receptor_sites[4 * rec_idx + 2];
            int r1 = receptor_sites[4 * rec_idx + 3];
            float theta = -1.0f;
            float3 dw = (float3)(0);
            if (r0 >= 0) {
                float3 tu, tw;
                float th = xbsh_angle_and_grad(px4.xyz - receptor[r0].xyz, wv, &tu, &tw);
                if (th > theta) { theta = th; dw = tw; }
            }
            if (r1 >= 0) {
                float3 tu, tw;
                float th = xbsh_angle_and_grad(px4.xyz - receptor[r1].xyz, wv, &tu, &tw);
                if (th > theta) { theta = th; dw = tw; }
            }
            float f, df, D, dD, wt;
            if (!xbsh_factors(rec_kind, theta, d, &f, &df, &D, &dD, &wt)) continue;
            float dEr = wt * dD * f, dEt = wt * D * df;
            result += (float4)(wv * (-dEr / r) + dw * (-dEt), wt * D * f);
        }
    }

    // 3. Ligand atom i as reference carbon for any ligand donor d (gradient only).
    for (int d_idx = 0; d_idx < ligand_atoms; ++d_idx) {
        int dk = sites[4 * d_idx];
        if (!xbsh_kind_enabled(dk)) continue;
        int ref0 = sites[4 * d_idx + 2], ref1 = sites[4 * d_idx + 3];
        if (ref0 != i && ref1 != i) continue;
        float4 px4 = positions[d_idx];
        float3 px = px4.xyz;
        float r_d = RADII[(int)px4.w];
        float3 boundary = clamp(px, lower, upper);
        int3 cell = min(convert_int3((boundary - lower) * (inverse_spacing / TILE)),
                        tiles.xyz - 1);
        int tile = index3(cell, tiles.xyz);
        for (int j = tile_offsets[tile]; j < tile_offsets[tile + 1]; ++j) {
            int rec_idx = tile_atoms[j];
            if (receptor_sites[4 * rec_idx + 1] <= 0) continue;
            float4 pa4 = receptor[rec_idx];
            float3 wv = px - pa4.xyz;
            float r2 = dot(wv, wv);
            if (r2 >= 64.0f) continue;
            float r = sqrt(fmax(r2, 1e-12f));
            float d = r - (r_d + RADII[(int)pa4.w]);
            if (d >= 0.0f) continue;
            float theta = -1.0f;
            int best_ref = -1;
            float3 du = (float3)(0);
            if (ref0 >= 0) {
                float3 tu, tw;
                float th = xbsh_angle_and_grad(px - positions[ref0].xyz, wv, &tu, &tw);
                if (th > theta) { theta = th; best_ref = ref0; du = tu; }
            }
            if (ref1 >= 0) {
                float3 tu, tw;
                float th = xbsh_angle_and_grad(px - positions[ref1].xyz, wv, &tu, &tw);
                if (th > theta) { theta = th; best_ref = ref1; du = tu; }
            }
            if (best_ref != i) continue;
            float f, df, D, dD, wt;
            if (!xbsh_factors(dk, theta, d, &f, &df, &D, &dD, &wt)) continue;
            float dEt = wt * D * df;
            result += (float4)(du * (-dEt), 0.0f);
        }
    }
    return result;
}
#endif

#ifdef SHOAL_CHI
#ifdef SHOAL_VINA_CARB
constant int VC_N[6] = {8, 7, 6, 6, 8, 9};
constant float VC_OFF[6] = {
    0.0f, -2.1283f, -0.12564512f, 1.02199245f, 0.0f, 0.0f
};
constant float VC_H[54] = {
    2.9769647f, 102.253304f, 10.7448006f, 3.6734458f, 2.0609465f, 6.1938868f, -2.1115302f, -98.001301f, 0.0f,
    450.54004f, 23.711851f, 5.9353332f, 22.467372f, 10.036006f, -18.140648f, 5.8822633f, 0.0f, 0.0f,
    4.6236628f, 4.6138745f, 4.9419173f, 0.4029015f, 0.7988766f, 0.2229922f, 0.0f, 0.0f, 0.0f,
    4.4681187f, 4.3820402f, 284.94495f, 4.7613403f, -169.19767f, -118.44055f, 0.0f, 0.0f, 0.0f,
    67.943135f, 6.1342114f, 3.2762873f, 0.7274867f, 2.5736227f, 5.7599597f, 3.4749264f, -0.7410005f, 0.0f,
    7.2485866f, 1.9f, 0.7410226f, 0.2f, 0.2870900f, 1.2259197f, 7.4106324f, -0.6148950f, -0.35f
};
constant float VC_C[54] = {
    -199.49437f, 170.59958f, -105.31355f, 6.2011667f, 91.655302f, -22.978697f, 83.601912f, 170.01229f, 0.0f,
    -330.77000f, 304.62498f, -152.08014f, -23.515992f, 120.96284f, -24.267776f, 19.632103f, 0.0f, 0.0f,
    5.0455839f, 362.48785f, 121.20232f, 241.42858f, 68.425080f, 192.92575f, 0.0f, 0.0f, 0.0f,
    1e-30f, 357.77065f, 146.64407f, 220.68312f, 147.37083f, 146.05661f, 0.0f, 0.0f, 0.0f,
    -59.539340f, 10.478609f, 54.296068f, 131.06774f, 245.10289f, 359.99999f, 321.67794f, 199.10690f, 0.0f,
    3.6060055f, 96.593082f, 141.66352f, 162.0f, 228.17131f, 292.20622f, 369.86770f, 271.31902f, 183.0f
};
constant float VC_W[54] = {
    677.80832f, 1696.7844f, 4724.5836f, 1347.7206f, 1500.0200f, 2122.2778f, 1254.1337f, 1598.7327f, 1.0f,
    4449.7622f, 8375.1929f, 6049.7722f, 606.89716f, 4037.8933f, 543.05099f, 897.92665f, 1.0f, 1.0f,
    5005.7524f, 2090.6319f, 2093.7521f, 456.82875f, 678.80718f, 347.24473f, 1.0f, 1.0f, 1.0f,
    1279.5877f, 6050.1416f, 1551.7567f, 5892.9414f, 1742.4754f, 1359.8287f, 1.0f, 1.0f, 1.0f,
    993.32358f, 945.77077f, 851.52814f, 1037.4121f, 2012.9945f, 1153.3974f, 2080.9705f, 522.18043f, 1.0f,
    2459.2392f, 2683.8866f, 1150.0476f, 400.0f, 272.20136f, 1134.5246f, 3499.1599f, 532.43719f, 100.0f
};
#else
constant float GT_OFF[16] = {
    -0.18250255f, -16.693959f, -3.3954390f, 0.17786286f,
    -17.451344f, 0.06861272f, -0.59324179f, 0.03621406f,
    -0.51714464f, -9.7730670f, -12.126766f, 0.14175118f,
    -0.95782569f, -3.5482497f, -4.9815707f, 0.07392441f
};
constant float GT_H[96] = {
    5.7867776f, 0.06922258f, 6.9786420f, 3.5971944f, 0.19777f, 6.0852449f,
    8.0195377f, 1.2163826f, 2.7221947f, 42.147784f, -25.422232f, 1.8042785f,
    0.34503904f, 8.6972137f, 6.3390434f, 8.0317412f, 0.19777f, 12.625300f,
    4.5701004f, 5.6614843f, 1.7801170f, 0.85861291f, -4.7463375f, 6.2268158f,
    23.544672f, 5.5624733f, 1.6450542f, 20.038741f, 1.7874663f, 14.636252f,
    3.6955570f, 4.6240815f, 2.0390218f, 0.16748342f, 0.0f, 5.0169744f,
    9.3720370f, 8.3011288f, 1.4564474f, 2.9115251f, 1.4737122f, 8.3197391f,
    5.9566654f, 1.1015697f, 0.57469613f, 122.90441f, -118.45031f, 5.6577927f,
    8.2133109f, 3.4241473f, 2.3308282f, 4.3425908f, 6.2591142f, 7.2046754f,
    13.433062f, 5.1539024f, 1.2638988f, 11.207992f, 10.171194f, 11.284461f,
    26.485990f, 7.3009345f, 8.9667622f, 12.989865f, 16.483074f, 19.708050f,
    4.0926510f, 2.6216552f, 4.6403259f, 0.44572689f, -0.11760640f, 3.7512382f,
    8.3035564f, 0.75487213f, 3.1789745f, 3.4069171f, -4.6711788f, 8.5660364f,
    3.3194508f, 4.3039445f, 3.1373009f, 4.5707633f, -4.6506008f, 9.7979456f,
    10.885773f, 7.0557851f, 7.2045211f, 0.36275700f, 10.414275f, 2830.2029f,
    3.5980414f, 0.79281017f, 0.70443345f, 4.4622615f, 2.1907865f, 3.0400461f
};
constant float GT_C[96] = {
    8.0980536f, 50.542569f, 124.41278f, 223.48379f, 308.199f, 351.89471f,
    383.86771f, 305.04588f, 241.28935f, 120.36692f, 120.73243f, 16.063165f,
    57.451426f, 8.6516934f, 137.77273f, 249.21855f, 308.199f, 340.33938f,
    356.36754f, 245.41571f, 194.66509f, 119.92146f, 44.429236f, 18.311998f,
    3.1016532f, 122.73122f, 84.859701f, 224.73127f, 311.05107f, 358.39168f,
    369.46537f, 241.42042f, 303.28895f, 175.36884f, 1111130.0f, -18.711532f,
    344.57031f, 249.38647f, 163.78107f, 126.03818f, -6.1106715f, -2.5612293f,
    360.05386f, 285.09356f, 236.41595f, 82.141803f, 82.433353f, -1.6476059f,
    1.7926839f, 167.97938f, 223.96629f, 254.69069f, 385.71921f, 320.03355f,
    358.04033f, 219.89361f, 170.29044f, 278.90443f, 113.01192f, -18.487675f,
    4.9501193f, 93.126499f, 219.64087f, 138.00846f, 258.81717f, 378.51995f,
    351.97143f, 290.45969f, 234.32062f, 111.44665f, 55.674609f, 0.01365008f,
    370.59425f, 277.54501f, 201.94569f, 122.42667f, 57.429536f, 25.461901f,
    365.79088f, 348.05608f, 202.87814f, 135.83845f, 45.619967f, 38.207230f,
    0.99568546f, 114.76501f, 206.10161f, 242.96550f, 357.18740f, -547.73194f,
    13.553234f, 85.858784f, 180.29318f, 241.84980f, 308.95941f, 357.64150f
};
constant float GT_W[96] = {
    2753.7623f, 1.2864092f, 2409.1841f, 1746.5252f, 0.193f, 722.16391f,
    2387.4605f, 257.82607f, 776.87456f, 61555.268f, 26011.697f, 464.74673f,
    0.07479650f, 679.45603f, 9446.3780f, 3234.5698f, 0.193f, 3773.1283f,
    3108.2162f, 1135.7637f, 953.38010f, 350.99371f, 1314.7661f, 3292.4355f,
    10747.501f, 1392.8873f, 608.52088f, 22924.160f, 421.99705f, 1034.6180f,
    1548.5935f, 1202.9002f, 516.84183f, 157.64401f, 240.0f, 3622.7942f,
    2750.8289f, 3399.6488f, 287.29098f, 2072.2270f, 36.598329f, 967.18143f,
    1364.4958f, 98.954977f, 254.92246f, 1321.6671f, 1240.5253f, 934.94906f,
    685.77603f, 6345.1794f, 384.85804f, 997.61823f, 3549.3798f, 3561.1347f,
    1899.9280f, 651.74786f, 255.36078f, 3198.2495f, 22269.652f, 2213.1976f,
    3212.6889f, 554.28667f, 1573.7808f, 1781.9041f, 10364.538f, 13848.947f,
    1724.5960f, 421.65339f, 1326.1752f, 200.07948f, 50.202562f, 913.54026f,
    2185.8085f, 0.02357232f, 4735.5544f, 1267.2516f, 1509.3706f, 7611.6735f,
    884.60273f, 14003.024f, 3547.9593f, 878.47367f, 798.90842f, 5681.8571f,
    3977.4783f, 1989.6810f, 8851.6934f, 342.89088f, 2567.3123f, 6025.9809f,
    901.91663f, 783.08357f, 230.63354f, 1312.0073f, 338.48537f, 1050.8466f
};
#endif

// Evaluate one carbohydrate CHI torsional energy term (energy-only, as upstream).
inline float chi_term_energy(
    float3 a, float3 b, float3 c, float3 d,
    int fn_idx, int neg_sign, int map_360, int kind
) {
    float3 ab = b - a, bc = c - b, cd = d - c;
    float3 n1 = cross(ab, bc), n2 = cross(bc, cd);
    float y = sqrt(dot(bc, bc)) * dot(ab, n2);
    float angle = atan2(y, dot(n1, n2)) * 57.2957795f;
    float val = 0.0f;
#ifdef SHOAL_VINA_CARB
    if (kind == 0) {
        float x = neg_sign ? -angle : angle;
        if (map_360 && x < 0.0f) x += 360.0f;
        val = VC_OFF[fn_idx];
        int count = VC_N[fn_idx];
        int offset = fn_idx * 9;
        for (int m = 0; m < count; ++m) {
            float dx = x - VC_C[offset + m];
            val += VC_H[offset + m] * native_exp(-(dx * dx) / VC_W[offset + m]);
        }
    } else {
        float x = angle < 0.0f ? angle + 360.0f : angle;
        float b0 = kind == 2 ? 0.21f : 0.0f;
        float b1 = kind == 2 ? 1.39f : 0.3f;
        float b2 = kind == 2 ? 0.0f : 1.0f;
        if (x < 120.0f) {
            float dx = x - 60.0f;
            val = 0.0025f * dx * dx + b0;
        } else if (x < 240.0f) {
            float dx = x - 180.0f;
            val = 0.0025f * dx * dx + b1;
        } else {
            float dx = x - 300.0f;
            val = 0.0025f * dx * dx + b2;
        }
    }
#else
    float x = angle < 0.0f ? angle + 360.0f : angle;
    val = GT_OFF[fn_idx];
    int offset = fn_idx * 6;
    for (int m = 0; m < 6; ++m) {
        float dx = x - GT_C[offset + m];
        val += GT_H[offset + m] * native_exp(-(dx * dx) / GT_W[offset + m]);
    }
#endif
    return val > 0.0f ? val : 0.0f;
}
#endif

// Fill one receptor grid tile for one atom type per workgroup.
// Lanes reuse the tile's receptor atoms from local memory.
__attribute__((reqd_work_group_size(TILE_LANES, 1, 1)))
kernel void make_maps(
    global const float4 *receptor, global const int *tile_offsets,
    global const int *tile_atoms, global float *maps, global const int *types,
    float4 origin, float spacing, int4 dims, int4 tiles
#ifdef SHOAL_DKOES_SCORING
    , global const float *receptor_charges
#endif
) {
    int lane = get_local_id(0);
    int tile = get_global_id(1);
    int type = types[get_global_id(2)];
    int3 base = point3(tile, tiles.xyz) * TILE;
    int3 point = base + point3(lane, (int3)(TILE));
    int valid = lane < TILE * TILE * TILE && all(point < dims.xyz);
    float3 xyz = origin.xyz + convert_float3(point) * spacing;
    int begin = tile_offsets[tile], end = tile_offsets[tile + 1];
    local float4 atoms[TILE_LANES];
#ifdef SHOAL_DKOES_SCORING
    local float charges[TILE_LANES];
#endif
    float total = 0.0f;
    for (int start = begin; start < end; start += TILE_LANES) {
        if (start + lane < end) {
            int atom = tile_atoms[start + lane];
            atoms[lane] = receptor[atom];
#ifdef SHOAL_DKOES_SCORING
            charges[lane] = receptor_charges[atom];
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (valid) {
            int count = min(TILE_LANES, end - start);
            for (int j = 0; j < count; ++j) {
                float4 other = atoms[j];
                float3 delta = xyz - other.xyz;
                float r2 = dot(delta, delta);
                if (r2 < CUTOFF2) {
                    int other_type = (int)other.w;
#ifdef SHOAL_DKOES_SCORING
                    // Charge-dependent ligand solvation factors into one
                    // common receptor grid plus the typed, zero-charge grids.
                    if (type == DKOES_CHARGE_MAP)
                        total += 0.01097f * DKOES_SOLVATION[other_type].y * dkoes_distance_factor(r2);
                    else {
                        float r = sqrt(r2);
                        total += contact(r, type, other_type).x +
                                 dkoes_solvation(r, type, other_type, 0.0f, charges[j]).x;
                    }
#else
                    total += contact(sqrt(r2), type, other_type).x;
#endif
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (valid) maps[type * dims.w + index3(point, dims.xyz)] = total;
}

#ifdef SHOAL_CELLS
// Store the eight corners at the lower grid vertex as two aligned reads.
// A lookup clamps the vertex to dims-2, so no boundary cell is needed.
kernel void pack_cells(global const float *maps, global float4 *cells, int4 dims, int n) {
    int v = get_global_id(0);
    if (v >= n) return;
    int dy = dims.x, dz = dims.x * dims.y;
    int k = v % dims.w;
    if (k % dy == dy - 1 || k % dz >= dz - dy || k >= dims.w - dz) return;
    int u = v + dz;
    cells[2 * v] = (float4)(maps[v], maps[v + 1], maps[v + dy], maps[v + dy + 1]);
    cells[2 * v + 1] = (float4)(maps[u], maps[u + 1], maps[u + dy], maps[u + dy + 1]);
}
#endif

// Interpolate the eight grid corners and return the Cartesian gradient in XYZ
// and energy in W.
inline float4 interpolate_map(
    int type, global const float *maps, int4 dims, int3 p, float3 f, float inverse_spacing
) {
    int base = type * dims.w + index3(p, dims.xyz);
#ifdef SHOAL_CELLS
    float4 lo = ((global const float4*)maps)[2 * base];
    float4 hi4 = ((global const float4*)maps)[2 * base + 1];
    float a = lo.x, b = lo.y, c = lo.z, d = lo.w;
    float e = hi4.x, g = hi4.y, h = hi4.z, i = hi4.w;
#else
    int dy = dims.x, dz = dims.x * dims.y;
    float a = maps[base],          b = maps[base + 1];
    float c = maps[base + dy],     d = maps[base + dy + 1];
    float e = maps[base + dz],     g = maps[base + dz + 1];
    float h = maps[base + dy + dz], i = maps[base + dy + dz + 1];
#endif
    float ab = mix(a, b, f.x), cd = mix(c, d, f.x);
    float eg = mix(e, g, f.x), hi = mix(h, i, f.x);
    float bottom = mix(ab, cd, f.y), top = mix(eg, hi, f.y);
    float energy = mix(bottom, top, f.z);
    float3 grad = (float3)(
        mix(mix(b - a, d - c, f.y), mix(g - e, i - h, f.y), f.z),
        mix(cd - ab, hi - eg, f.z),
        top - bottom
    ) * inverse_spacing;
    return (float4)(grad, energy);
}

// Read the search grid at a point, soften clashes, and add the box penalty.
inline float4 map_gradient(
    float3 point, int type, global const float *maps, int4 dims,
    float4 origin, float inverse_spacing
#ifdef SHOAL_DKOES_SCORING
    , float charge
#endif
) {
    float3 u = (point - origin.xyz) * inverse_spacing;
    float3 v = clamp(u, (float3)(0), convert_float3(dims.xyz - 1));
    int3 p = min(convert_int3(v), dims.xyz - 2);
    float3 fractions = v - convert_float3(p);
    float4 sample = interpolate_map(type, maps, dims, p, fractions, inverse_spacing);
#ifdef SHOAL_DKOES_SCORING
    sample += fabs(charge) * interpolate_map(DKOES_CHARGE_MAP, maps, dims, p,
                                            fractions, inverse_spacing);
#endif
    float3 grad = sample.xyz;
    float energy = sample.w;
    // Moderate early clashes to allow initially overlapping poses to relax.
    float attenuation = 10.0f / (10.0f + fmax(energy, 0.0f));
    energy *= attenuation;
    grad *= attenuation * attenuation;
    float3 outside = (u - v) / inverse_spacing;
    grad = select(grad, 25.0f * outside, isgreater(fabs(outside), (float3)(0)));
    energy += 12.5f * dot(outside, outside);
    return (float4)(grad, energy);
}

#ifdef SHOAL_AD4
// Cap positive energy smoothly and scale its gradient by the chain rule.
inline float4 soften_positive(float4 sample, float limit) {
    float factor = limit / (limit + fmax(sample.w, 0.0f));
    return (float4)(sample.xyz * (factor * factor), sample.w * factor);
}

// Combine AutoGrid4 affinity, electrostatic, and desolvation samples.
// The exact flag disables the additional softening used during search.
inline float4 ad4_map_gradient(
    float3 point, int type, float charge, global const float *maps, int4 dims,
    float4 origin, float inverse_spacing, int exact
) {
    float3 u = (point - origin.xyz) * inverse_spacing;
    float3 v = clamp(u, (float3)(0), convert_float3(dims.xyz - 1));
    int3 p = min(convert_int3(v), dims.xyz - 2);
    float3 f = v - convert_float3(p);
    float4 affinity = interpolate_map(type, maps, dims, p, f, inverse_spacing);
    float4 electrostatic = interpolate_map(AD4_ELECTROSTATIC, maps, dims, p, f, inverse_spacing);
    float4 desolvation = interpolate_map(AD4_DESOLVATION, maps, dims, p, f, inverse_spacing);
    float4 result = soften_positive(affinity, 1000.0f) +
                    charge * soften_positive(electrostatic, 1000.0f) +
                    fabs(charge) * soften_positive(desolvation, 1000.0f);
    if (!exact) result = soften_positive(result, 10.0f);
    float3 outside = (u - v) / inverse_spacing;
    result.xyz = select(result.xyz, 25.0f * outside, isgreater(fabs(outside), (float3)(0)));
    result.w += 12.5f * dot(outside, outside);
    return result;
}
#endif

// Evaluate direct contacts with rigid receptor atoms in the local tile.
// Return the Cartesian gradient and energy, including the box penalty.
inline float4 receptor_gradient(
    float3 point, int type, global const float4 *receptor,
    global const int *tile_offsets, global const int *tile_atoms,
    float4 origin, float inverse_spacing, int4 dims, int4 tiles
#ifdef SHOAL_DKOES_SCORING
    , float charge, global const float *receptor_charges
#endif
) {
    float3 lower = origin.xyz;
    float3 upper = lower + convert_float3(dims.xyz - 1) / inverse_spacing;
    float3 boundary = clamp(point, lower, upper);
    // Map construction still uses TILE. Streaming can supply a finer list for refinement.
#ifdef SHOAL_PACKED_CONTACTS
    const float tile_width = SHOAL_CONTACT_WIDTH;
#else
    const float tile_width = TILE;
#endif
    int3 cell = min(convert_int3((boundary - lower) * (inverse_spacing / tile_width)),
                    tiles.xyz - 1);
    int tile = index3(cell, tiles.xyz);
    float4 result = (float4)(0);
    // Tile contacts are chosen for the box. For a point outside the box,
    // evaluate on its boundary and add a differentiable wall.
    for (int j = tile_offsets[tile]; j < tile_offsets[tile + 1]; ++j) {
#ifdef SHOAL_PACKED_CONTACTS
        float4 atom = ((const float4*)tile_atoms)[j];
#else
        int index = tile_atoms[j];
        float4 atom = receptor[index];
#endif
        float3 delta = boundary - atom.xyz;
        float r2 = dot(delta, delta);
        if (r2 < CUTOFF2) {
            float r = sqrt(fmax(r2, 1e-12f));
#ifdef SHOAL_PACKED_CONTACTS
            // Decode the radius exactly. Bits 25..27 encode compatible contact types.
            uint word = as_uint(atom.w);
            float radius = __uint_as_float(0x3f000000u + (word & 0x1ffffffu));
            int flags = word >> 25;
            int matches = (hydrophobic(type) + 4 * donor(type) + 2 * acceptor(type)) & flags;
            float2 value = pair_meta(r, RADII[type], radius, matches & 1, matches & 6);
#else
            float2 value = contact(r, type, (int)atom.w);
#endif
#ifdef SHOAL_DKOES_SCORING
            value += dkoes_solvation(r, type, (int)atom.w, charge, receptor_charges[index]);
#endif
            result += (float4)(delta * (value.y / r), value.x);
        }
    }
    float3 outside = point - boundary;
    result.xyz = select(result.xyz, 25.0f * outside, isgreater(fabs(outside), (float3)(0)));
    result.w += 12.5f * dot(outside, outside);
    return result;
}

#if defined(SHOAL_FLEX) && !defined(SHOAL_AD4)
// Evaluate contacts between one moving side-chain atom and its allowed rigid neighbors.
inline float4 sidechain_gradient(
    float3 point, int type, int sidechain_atom, global const float4 *receptor,
#ifdef SHOAL_FLEX_TILES
    global const int *flex_offsets, global const float4 *flex_neighbors
#else
    global const int *flex_offsets, global const int *flex_neighbors
#endif
#ifdef SHOAL_DKOES_SCORING
    , float charge, global const float *receptor_charges
#endif
) {
    float4 result = (float4)(0);
#ifdef SHOAL_FLEX_TILES
    int stop = flex_offsets[3 * sidechain_atom + 2];
    for (int j = flex_offsets[3 * sidechain_atom + 1]; j < stop; j += WIDTH) {
        float4 atom = flex_neighbors[j];
#else
    for (int j = flex_offsets[sidechain_atom]; j < flex_offsets[sidechain_atom + 1]; ++j) {
        int index = flex_neighbors[j];
        float4 atom = receptor[index];
#endif
        float3 delta = point - atom.xyz;
        float r2 = dot(delta, delta);
        if (r2 < CUTOFF2) {
            float r = sqrt(fmax(r2, 1e-12f));
#ifdef SHOAL_LIN_F9
            float2 value = linf9_contact(r, type, (int)atom.w, 0);
#else
            float2 value = contact(r, type, (int)atom.w);
#endif
#ifdef SHOAL_DKOES_SCORING
            value += dkoes_solvation(r, type, (int)atom.w, charge, receptor_charges[index]);
#endif
            result += (float4)(delta * (value.y / r), value.x);
        }
    }
    return result;
}
#endif

// Rotate a point about a unit axis using the supplied cosine and sine.
inline float3 turn(float3 point, float3 axis, float2 cs) {
    return point * cs.x + cross(axis, point) * cs.y +
           axis * (dot(axis, point) * (1.0f - cs.x));
}

// Apply a unit quaternion in XYZ, scalar order to a point.
inline float3 rotate(float4 q, float3 point) {
    float3 twist = 2.0f * cross(q.xyz, point);
    return point + q.w * twist + cross(q.xyz, twist);
}

// Apply a world-frame rotation update and renormalize the quaternion.
inline float4 rotation_step(float4 q, float3 delta) {
    float angle2 = dot(delta, delta);
    if (angle2 < 1e-16f) return q;
    float angle = sqrt(angle2);
    float3 axis = delta * (sin(0.5f * angle) / angle);
    float w = cos(0.5f * angle);
    return normalize((float4)(w * q.xyz + q.w * axis + cross(axis, q.xyz),
                              w * q.w - dot(axis, q.xyz)));
}

// Apply nested torsions from the inside out, then transform ligand atoms
// into the receptor frame. Flexible receptor atoms skip the rigid-body transform.
inline float3 transform_atom(
    int i, global const float4 *base, global const uint *membership,
    global const int2 *axes, global const float4 *unit_axes,
    local const float2 *trig, local const float *p
#ifdef SHOAL_FLEX
    , int ligand_atoms
#endif
#if MAX_TORSIONS > WIDTH
    , int atoms, int torsions
#endif
) {
    float3 point = base[i].xyz;
#if MAX_TORSIONS > WIDTH
    for (int word = (torsions - 1) / 32; word >= 0; --word) {
        uint mask = membership[word * atoms + i];
#else
    uint mask = membership[i];
#endif
    // Inner rotations act first when applied to a point in the input frame.
    while (mask) {
        int bit = 31 - clz(mask);
#if MAX_TORSIONS > WIDTH
        int j = 32 * word + bit;
#else
        int j = bit;
#endif
        int pivot = axes[j].x;
        float3 center = base[pivot].xyz;
        point = center + turn(point - center, unit_axes[j].xyz, trig[j]);
        mask ^= (1u << bit);
    }
#if MAX_TORSIONS > WIDTH
    }
#endif
#ifdef SHOAL_FLEX
    if (i >= ligand_atoms) return point;
#endif
    return rotate(vload4(0, p + 3), point) + vload3(0, p);
}

// Each work-item checks one pose pair. Near the cutoff, leave the decision
// to the host so a different float32 summation order cannot flip it.
kernel void pose_conflicts(
    global const float4 *coords, global const int *heavy,
    global const int *order, global const int *references,
    global uchar *conflicts, int atoms, int heavy_atoms, int previous,
    int rows, int columns, int start, float squared_cutoff, float tolerance
) {
    int col = get_global_id(0), row = get_global_id(1);
    if (row >= rows || col >= columns) return;
    int output = row * columns + col;
    if (col >= previous + row) {
        conflicts[output] = 0;
        return;
    }
    int a = order[start + row] * atoms;
    int b = (col < previous ? references[col] : order[start + col - previous]) * atoms;
    float distance2 = 0.0f;
    for (int k = 0; k < heavy_atoms; ++k) {
        int i = heavy[k];
        float3 d = coords[a + i].xyz - coords[b + i].xyz;
        distance2 += dot(d, d);
#ifdef SHOAL_FAST_PAIR
        if (distance2 > squared_cutoff + tolerance) break;
#endif
    }
    conflicts[output] = distance2 < squared_cutoff - tolerance ? 1
        : (!isfinite(distance2) || distance2 <= squared_cutoff + tolerance ? 2 : 0);
}

// A key orders finite float scores and breaks ties by original pose index.
static ulong score_key(float score, uint index) {
    uint raw = as_uint(score);
    if ((raw & 0x7fffffffu) == 0u)
        raw = 0u;
    uint ordered = raw ^ (raw & 0x80000000u ? 0xffffffffu : 0x80000000u);
    return ((ulong)ordered << 32) | (ulong)index;
}

// Convert scores to stable keys and sort each block in local memory.
__attribute__((reqd_work_group_size(RANK_LANES, 1, 1)))
kernel void rank_blocks(global const float *scores, global ulong *keys, int count) {
    local ulong block[RANK_BLOCK];
    int lane = get_local_id(0);
    int start = get_group_id(0) * RANK_BLOCK;
    for (int i = lane; i < RANK_BLOCK; i += RANK_LANES) {
        int index = start + i;
        block[i] = index < count ? score_key(scores[index], index) : (ulong)(-1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int width = 2; width <= RANK_BLOCK; width *= 2) {
        for (int stride = width / 2; stride > 0; stride /= 2) {
            for (int pair = lane; pair < RANK_BLOCK / 2; pair += RANK_LANES) {
                int left = pair + (pair / stride) * stride;
                int right = left + stride;
                ulong a = block[left], b = block[right];
                if (((left & width) == 0 && a > b) || ((left & width) != 0 && a < b)) {
                    block[left] = b;
                    block[right] = a;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    for (int i = lane; i < RANK_BLOCK; i += RANK_LANES)
        keys[start + i] = block[i];
}

// Merge adjacent sorted runs by finding each key's rank in the opposite run.
kernel void merge_ranks(global const ulong *input, global ulong *output, int width) {
    int index = get_global_id(0);
    int group = index / (2 * width);
    int offset = index - 2 * width * group;
    int side = offset >= width;
    int peer = 2 * width * group + (side ? 0 : width);
    ulong target = input[index];
    int lo = 0, hi = width;

    // Stable merges use lower bound in the right run and upper bound in the left.
    // The distinction is only needed for identical padding keys.
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        ulong other = input[peer + mid];
        if (other < target || (side && other == target))
            lo = mid + 1;
        else
            hi = mid;
    }
    output[2 * width * group + offset - side * width + lo] = target;
}

// Each row is one possible winner. It marks later poses this winner can reject.
// A word of candidates is computed by 32 work-items and packed in local memory.
__attribute__((reqd_work_group_size(32, 4, 1)))
kernel void compare_poses(
    global const float4 *coords, global const int *heavy, global const ulong *order,
    global const int *selection, global uint2 *conflicts, int atoms, int heavy_atoms,
    int rows, int words, int start, float cutoff, float tolerance, int base
) {
    int lane = get_local_id(0), slot = get_local_id(1) * 32;
    int candidate = get_global_id(0), pivot = get_global_id(1);
    selection += base;
    int previous = selection[0];
    uint flag = 0;
    if (pivot < previous + rows && candidate < rows && candidate > pivot - previous) {
        int a = (pivot < previous ? selection[pivot + 2] : (int)(uint)order[start + pivot - previous]) * atoms;
        int b = (int)(uint)order[start + candidate] * atoms;
        float sum = 0.0f;
        for (int k = 0; k < heavy_atoms; ++k) {
            int i = heavy[k];
            float3 d = coords[a + i].xyz - coords[b + i].xyz;
            sum += dot(d, d);
#ifdef SHOAL_FAST_PAIR
            if (sum > cutoff + tolerance) break;
#endif
        }
        flag = sum < cutoff - tolerance ? 1u
             : (!isfinite(sum) || sum <= cutoff + tolerance ? 2u : 0u);
    }
    local uint tags[128];
    tags[slot + lane] = flag;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && pivot < previous + rows) {
        uint2 masks = (uint2)(0);
        for (int bit = 0; bit < 32; ++bit) {
            uint tag = tags[slot + bit];
            masks.x |= (uint)(tag == 1u) << bit;
            masks.y |= (uint)(tag == 2u) << bit;
        }
        conflicts[pivot * words + get_group_id(0)] = masks;
    }
}

// The ordered decisions are serial. The distance tests above are independent.
// A pivot masks an entire word at once rather than rejecting later rows one by one.
kernel void keep_poses(
    global const uint2 *conflicts, global const ulong *order, global int *selection,
    int rows, int words, int start, int target, int base
) {
    local uint blocked[BLOCKED_WORDS];
    local uint uncertain[BLOCKED_WORDS];
    selection += base;
    int previous = selection[0];
    int chosen = previous;
    for (int word = 0; word < words; ++word) {
        uint mask = 0;
        uint ambiguous = 0;
        for (int pivot = 0; pivot < previous; ++pivot) {
            uint2 bits = conflicts[pivot * words + word];
            mask |= bits.x;
            ambiguous |= bits.y;
        }
        blocked[word] = mask;
        uncertain[word] = ambiguous;
    }

    for (int word = 0; word < words && chosen < target; ++word) {
        while (blocked[word] != 0xffffffffu && chosen < target) {
            uint free = ~blocked[word];
            int bit = 31 - clz(free & (0u - free));
            int position = 32 * word + bit;
            if (position >= rows)
                break;

            uint candidate = 1u << bit;
            // An imprecise distance already ruled out by a known conflict
            // cannot change the ordered decision.
            if (uncertain[word] & candidate) {
                selection[1] = 1;
                return;
            }
            selection[2 + chosen++] = (int)(uint)order[start + position];
            blocked[word] |= candidate;
            for (int update = word; update < words; ++update) {
                uint2 bits = conflicts[(previous + position) * words + update];
                blocked[update] |= bits.x;
                uncertain[update] |= bits.y;
            }
        }
    }
    selection[0] = chosen;
}

#ifdef SHOAL_WARP_REDUCE
// One full 32-lane NVIDIA warp owns each pose. Every lane gets the same sum.
inline float warp_sum(float value) {
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        uint other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;"
            : "=r"(other) : "r"(as_uint(value)), "r"(offset));
        value += as_float(other);
    }
    return value;
}
#endif

// Relax one candidate pose per workgroup by projecting Cartesian gradients
// onto translation, rotation, and torsions. Return the best state encountered.
// The host derives relax_batch from this signature and the initial pose index.
__attribute__((reqd_work_group_size(WIDTH, 1, 1)))
kernel void relax(
    global const float *initial, global float *states, global float2 *scores,
    global float4 *output_coords, global const float4 *base,
    global const uint *membership, global const int2 *axes,
    global const float4 *unit_axes, global const int *peer_offsets,
    global const int *peers,
#ifdef SHOAL_CHARGES
    global const float *charges,
#endif
#ifdef SHOAL_XBSH
    global const int *sites,
#endif
#ifdef SHOAL_CHI
    global const int *chi_bounds, global const int *chi_terms,
#endif
    global const float *maps,
    global const float4 *receptor, global const int *tile_offsets,
    global const int *tile_atoms,
#ifdef SHOAL_DKOES_SCORING
    global const float *receptor_charges,
#endif
#ifdef SHOAL_XBSH
    global const int *receptor_sites,
#endif
#ifdef SHOAL_FLEX
#ifdef SHOAL_AD4
    global const uchar *flex_movable,
#else
#ifdef SHOAL_FLEX_TILES
    global const int *flex_offsets, global const float4 *flex_neighbors,
#else
    global const int *flex_offsets, global const int *flex_neighbors,
#endif
#endif
#endif
    float4 origin, float inverse_spacing, int4 dims, int4 tiles, int atoms, int torsions,
#ifdef SHOAL_FLEX
    int ligand_atoms,
#endif
    int iterations,
    float rate, int exact, int pose_offset
) {
    int lane = get_local_id(0), pose = get_group_id(0) + pose_offset;
#ifndef SHOAL_FLEX
    int ligand_atoms = atoms;
#endif
    int stride = 7 + torsions, parameters = 6 + torsions;
    local float p[7 + MAX_TORSIONS], best[7 + MAX_TORSIONS];
    local float update[MAX_PARAMETERS];
    local float2 trig[MAX_TORSIONS];
    local float4 positions[MAX_ATOMS], gradients[MAX_ATOMS];
#ifndef SHOAL_WARP_REDUCE
    local float2 partial[WIDTH];
    local int improved;
#endif
#ifdef SHOAL_CL_PROJECTION
    // Assign one lane to each scoring atom when possible. Keep transform,
    // peer and reduction indices in the prepared atom order.
    local int active_atoms[MAX_ATOMS], active_count;
    local float intra_energy[MAX_ATOMS];
    // Pad the atom dimension so different components access different banks.
    local float rigid[6][MAX_ATOMS + 1];
    if (lane == 0) {
        int n = 0;
        for (int i = 0; i < atoms; ++i)
            if (base[i].w >= 0.0f) active_atoms[n++] = i;
        active_count = n;
    }
    // Initialize skipped atoms once. The first loop barrier publishes this layout.
    for (int i = lane; i < atoms; i += WIDTH) {
        gradients[i] = (float4)(0);
        intra_energy[i] = 0.0f;
        for (int j = 0; j < 6; ++j) rigid[j][i] = 0.0f;
    }
#endif
    float2 best_value = (float2)(INFINITY);
#if MAX_PARAMETERS > 2 * WIDTH
    float4 first = (float4)(0), second = (float4)(0);
#else
    float2 first = (float2)(0), second = (float2)(0);
#endif
    for (int j = lane; j < stride; j += WIDTH) p[j] = initial[pose * stride + j];

#ifdef SHOAL_PAIR_MASKS
    // The prepared rigid Vina peer lists are unique and in ascending order.
    uint peer_bits = 0;
    if (lane < atoms)
        for (int k = peer_offsets[lane]; k < peer_offsets[lane + 1]; ++k)
            peer_bits |= 1u << peers[k];
    int type_self = lane < atoms ? (int)base[lane].w : -1;
    float radius_self = type_self >= 0 ? RADII[type_self] : 0.0f;
    uint hyd_mask = __ballot_sync(0xffffffffu, hydrophobic(type_self));
    uint d_mask = __ballot_sync(0xffffffffu, donor(type_self));
    uint a_mask = __ballot_sync(0xffffffffu, acceptor(type_self));
    hyd_mask = hydrophobic(type_self) ? hyd_mask : 0u;
    uint hb_mask = (donor(type_self) ? a_mask : 0u) | (acceptor(type_self) ? d_mask : 0u);
#elif defined(SHOAL_WIDE_MASKS)
    // A 48-atom pose can assign a second atom to lanes 0-15. Build each
    // lane's two peer sets once. Bit order preserves the prepared peer order.
    ulong peer_lo = 0, peer_hi = 0;
    for (int i = lane; i < atoms; i += WIDTH) {
        ulong mask = 0;
        for (int k = peer_offsets[i]; k < peer_offsets[i + 1]; ++k)
            mask |= 1ULL << peers[k];
        if (i < WIDTH) peer_lo = mask;
        else peer_hi = mask;
    }
    ulong hyd_types = 0, donor_types = 0, acceptor_types = 0;
    for (int j = 0; j < MAX_ATOMS; j += WIDTH) {
        int type = lane + j < atoms ? (int)base[lane + j].w : -1;
        hyd_types |= (ulong)__ballot_sync(0xffffffffu, hydrophobic(type)) << j;
        donor_types |= (ulong)__ballot_sync(0xffffffffu, donor(type)) << j;
        acceptor_types |= (ulong)__ballot_sync(0xffffffffu, acceptor(type)) << j;
    }
#endif
#ifdef SHOAL_CL_REUSE
#ifndef SHOAL_CL_BATCH
    int pose_count = get_num_groups(0);
#endif
    float3 prior = (float3)(0);
#endif
    for (int step = 0; step <= iterations; ++step) {
#ifdef SHOAL_CL_REUSE
        // Follow CUDA's schedule for this ligand, independent of its batch
        // neighbors. A short grid population always evaluates every step.
        const int refresh = exact
            ? (step % 6 == 0 || step >= iterations - 4)
            : (pose_count % 8 != 0 || step % 4 == 0 || step == iterations);
#else
        const int refresh = 1;
#endif
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = lane; j < torsions; j += WIDTH) {
            float cosine;
            float sine = sincos(p[7 + j], &cosine);
            trig[j] = (float2)(cosine, sine);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = lane; i < atoms; i += WIDTH) {
            float3 point = transform_atom(i, base, membership, axes, unit_axes, trig, p
#ifdef SHOAL_FLEX
                                          , ligand_atoms
#endif
#if MAX_TORSIONS > WIDTH
                                          , atoms, torsions
#endif
            );
#ifdef SHOAL_PAIR_MASKS
            positions[i] = (float4)(point, radius_self);
#elif defined(SHOAL_WIDE_MASKS)
            int type = (int)base[i].w;
            positions[i] = (float4)(point, type >= 0 ? RADII[type] : 0.0f);
#else
            positions[i] = (float4)(point, base[i].w);
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#ifdef SHOAL_FLEX_TILES
        // Schedule long side-chain neighbor lists together, then restore the
        // original atom order before the energy reduction or gradient update.
        for (int k = lane; k < atoms - ligand_atoms; k += WIDTH) {
            int i = ligand_atoms + flex_offsets[3 * k];
            gradients[i] = sidechain_gradient(positions[i].xyz, (int)positions[i].w, k,
                                               receptor, flex_offsets, flex_neighbors);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
        float2 energy = (float2)(0);
#ifdef SHOAL_CL_PROJECTION
        for (int slot = lane; slot < active_count; slot += WIDTH) {
            int i = active_atoms[slot];
#else
        for (int i = lane; i < atoms; i += WIDTH) {
#endif
            float4 point = positions[i];
#ifdef SHOAL_PAIR_MASKS
            int type = type_self;
#elif defined(SHOAL_WIDE_MASKS)
            int type = (int)base[i].w;
#else
            int type = (int)point.w;
#endif
            float4 grad = (float4)(0);
            if (type >= 0) {
#ifdef SHOAL_FLEX
                if (i >= ligand_atoms) {
#ifdef SHOAL_FLEX_TILES
                    grad = gradients[i];
#elif defined(SHOAL_AD4)
                    if (flex_movable[i - ligand_atoms])
                        grad = ad4_map_gradient(point.xyz, type, charges[i], maps, dims,
                                                origin, inverse_spacing, exact);
#else
                    grad = sidechain_gradient(point.xyz, type, i - ligand_atoms, receptor,
                                              flex_offsets, flex_neighbors
#ifdef SHOAL_DKOES_SCORING
                                              , charges[i], receptor_charges
#endif
                    );
#endif
                    energy.y += grad.w;
                } else {
#endif
#ifdef SHOAL_AD4
                grad = ad4_map_gradient(point.xyz, type, charges[i], maps, dims,
                                        origin, inverse_spacing, exact);
#else
                if (exact && refresh)
                    grad = receptor_gradient(point.xyz, type, receptor, tile_offsets, tile_atoms,
                                             origin, inverse_spacing, dims, tiles
#ifdef SHOAL_DKOES_SCORING
                                             , charges[i], receptor_charges
#endif
                    );
                else
                    grad = map_gradient(point.xyz, type, maps, dims, origin, inverse_spacing
#ifdef SHOAL_DKOES_SCORING
                                        , charges[i]
#endif
                    );
#endif
#ifdef SHOAL_XBSH
                grad += xbsh_atom_gradient(i, ligand_atoms, positions, sites,
                                           receptor, receptor_sites, tile_offsets, tile_atoms,
                                           origin, inverse_spacing, dims, tiles);
#endif
#ifndef SHOAL_CL_PROJECTION
                energy.x += grad.w;
#endif
#ifdef SHOAL_FLEX
                }
#endif
                float intra = 0.0f;
#ifdef SHOAL_CL_REUSE
                float3 original = grad.xyz;
                if (refresh)
#endif
#ifdef SHOAL_PAIR_MASKS
                for (uint todo = peer_bits; todo; todo &= todo - 1) {
                    int peer = __ffs(todo) - 1;
#elif defined(SHOAL_WIDE_MASKS)
                ulong hyd = hydrophobic(type) ? hyd_types : 0;
                ulong hb = (donor(type) ? acceptor_types : 0) | (acceptor(type) ? donor_types : 0);
                for (ulong todo = i < WIDTH ? peer_lo : peer_hi; todo; todo &= todo - 1) {
                    int peer = __ffsll(todo) - 1;
#else
                for (int k = peer_offsets[i]; k < peer_offsets[i + 1]; ++k) {
                    int peer = peers[k];
#endif
                    float4 other = positions[peer];
                    float3 delta = point.xyz - other.xyz;
                    float r2 = dot(delta, delta);
                    if (r2 < INTRA_CUTOFF2) {
                        float r = sqrt(fmax(r2, 1e-12f));
#ifdef SHOAL_AD4
                        float2 value = ad4_contact(r, type, (int)other.w, charges[i], charges[peer]);
#elif defined(SHOAL_PAIR_MASKS)
                        uint bit = 1u << peer;
                        float2 value = pair_meta(r, radius_self, other.w, hyd_mask & bit, hb_mask & bit);
#elif defined(SHOAL_WIDE_MASKS)
                        ulong bit = 1ULL << peer;
                        float2 value = pair_meta(r, point.w, other.w, (hyd & bit) != 0, (hb & bit) != 0);
#elif defined(SHOAL_LIN_F9)
#ifdef SHOAL_FLEX
                        int cross_pair = (i < ligand_atoms) != (peer < ligand_atoms);
#else
                        int cross_pair = 0;
#endif
                        float2 value = linf9_contact(r, type, (int)other.w, cross_pair);
#else
                        float2 value = contact(r, type, (int)other.w);
#ifdef SHOAL_DKOES_SCORING
                        value += dkoes_solvation(r, type, (int)other.w, charges[i], charges[peer]);
#endif
#endif
#ifdef SHOAL_FLEX
                        if ((i < ligand_atoms) != (peer < ligand_atoms))
                            energy.x += 0.5f * value.x;
                        else
#endif
                            intra += value.x;
                        grad.xyz += delta * (value.y / r);
                    }
                }
#ifdef SHOAL_CL_REUSE
                if (refresh) prior = grad.xyz - original;
                else grad.xyz += prior;
#endif
#ifdef SHOAL_CL_PROJECTION
                intra_energy[i] = 0.5f * intra;
#else
                energy.y += 0.5f * intra;
#endif
            }
            gradients[i] = grad;
#ifdef SHOAL_CL_PROJECTION
            // Compute torque once while this atom's gradient is available.
            float3 torque = cross(point.xyz - vload3(0, p), grad.xyz);
            rigid[0][i] = grad.x;
            rigid[1][i] = grad.y;
            rigid[2][i] = grad.z;
            rigid[3][i] = torque.x;
            rigid[4][i] = torque.y;
            rigid[5][i] = torque.z;
#endif
        }
#ifdef SHOAL_CL_PROJECTION
        // Restore the original lane sums, including the upper 16 atom slots.
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = lane; i < atoms; i += WIDTH)
            energy += (float2)(gradients[i].w, intra_energy[i]);
#endif
#ifdef SHOAL_CHI
        int chi_start = chi_bounds[0], chi_count = chi_bounds[1];
        for (int k = lane; k < chi_count; k += WIDTH) {
            int base_k = 8 * (chi_start + k);
            energy.y += chi_term_energy(
                positions[chi_terms[base_k]].xyz,
                positions[chi_terms[base_k + 1]].xyz,
                positions[chi_terms[base_k + 2]].xyz,
                positions[chi_terms[base_k + 3]].xyz,
                chi_terms[base_k + 4], chi_terms[base_k + 5],
                chi_terms[base_k + 6], chi_terms[base_k + 7]
            );
        }
#endif
#ifdef SHOAL_WARP_REDUCE
        int improved;
#endif
        // A partial gradient update cannot replace the best complete score.
        if (refresh) {
#ifdef SHOAL_WARP_REDUCE
            float2 value = (float2)(warp_sum(energy.x), warp_sum(energy.y));
            improved = value.x + value.y < best_value.x + best_value.y;
            if (improved) best_value = value;
#else
            partial[lane] = energy;
            barrier(CLK_LOCAL_MEM_FENCE);
#ifdef SHOAL_CL_THROUGHPUT
            // The lower half of each CUDA butterfly stage suffices for
            // lane zero. All work-items take the same barriers on OpenCL.
            for (int offset = WIDTH / 2; offset; offset >>= 1) {
                if (lane < offset) partial[lane] += partial[lane + offset];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
#endif
            if (lane == 0) {
#ifdef SHOAL_CL_THROUGHPUT
                float2 value = partial[0];
#else
                float2 value = (float2)(0);
                for (int i = 0; i < WIDTH; ++i) value += partial[i];
#endif
                improved = value.x + value.y < best_value.x + best_value.y;
                if (improved) best_value = value;
            }
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (refresh && improved) {
            for (int j = lane; j < stride; j += WIDTH) best[j] = p[j];
        }
        if (step == iterations) break;

#ifndef SHOAL_CL_PROJECTION
        float3 translation = vload3(0, p);
#endif
        float decay = (float)(iterations - step) / iterations;
        float scale = rate * (0.035f + 0.965f * decay * decay);
        // One lane per DoF projects the Cartesian energy gradients onto the
        // translation, world-frame rotation and current rotatable bond axes.
        for (int j = lane; j < parameters; j += WIDTH) {
            float grad = 0.0f;
#if defined(SHOAL_CUDA_PIPELINE) && MAX_ATOMS <= 64
            // One loop over rigid ligand atoms for all three kinds of DoF.
            // These shapes have at most one torsion mask word per atom.
            float3 pivot = translation;
            float3 axis = (float3)(0.0f);
            if (j >= 6) {
                int2 ends = axes[j - 6];
                pivot = positions[ends.x].xyz;
                axis = normalize(positions[ends.y].xyz - pivot);
            }
            for (int i = 0; i < atoms; ++i) {
                float3 g = gradients[i].xyz;
                float3 t = cross(positions[i].xyz - pivot, g);
                if (j < 3) grad += g[j];
                else if (j < 6) grad += t[j - 3];
                else if (membership[i] & (1u << ((j - 6) & 31))) grad += dot(axis, t);
            }
#else
#ifdef SHOAL_CL_PROJECTION
            if (j < 6) {
#pragma unroll 4
                for (int i = 0; i < atoms; ++i) grad += rigid[j][i];
#else
            if (j < 3) {
                for (int i = 0; i < ligand_atoms; ++i) grad += gradients[i][j];
            } else if (j < 6) {
                for (int i = 0; i < ligand_atoms; ++i) {
                    float3 torque = cross(positions[i].xyz - translation, gradients[i].xyz);
                    grad += torque[j - 3];
                }
#endif
            } else {
                int bond = j - 6;
                int2 ends = axes[bond];
                float3 pivot = positions[ends.x].xyz;
                float3 axis = normalize(positions[ends.y].xyz - pivot);
                uint mask = 1u << (bond % 32);
                global const uint *affected = membership + (bond / 32) * atoms;
#ifdef SHOAL_FLEX_TILES
                int range_code = (int)unit_axes[bond].w;
                int begin = range_code / 512, end = range_code % 512;
#else
                int begin = 0, end = atoms;
#endif
                for (int i = begin; i < end; ++i) {
                    if (affected[i] & mask)
                        grad += dot(axis, cross(positions[i].xyz - pivot, gradients[i].xyz));
                }
            }
#endif
            int slot = j / WIDTH;
            first[slot] = 0.85f * first[slot] + 0.15f * grad;
            second[slot] = 0.98f * second[slot] + 0.02f * grad * grad;
            float weight = j < 3 ? 1.0f : 0.52f;
            update[j] = -scale * weight * first[slot] / (sqrt(second[slot]) + 1e-5f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 3) {
            p[lane] += update[lane];
        } else if (lane == 3) {
            float4 q = rotation_step(vload4(0, p + 3), vload3(0, update + 3));
            vstore4(q, 0, p + 3);
        }
        for (int j = lane; j < torsions; j += WIDTH) p[7 + j] += update[6 + j];
    }

    for (int j = lane; j < stride; j += WIDTH) states[pose * stride + j] = best[j];
    if (lane == 0) scores[pose] = best_value;
    if (output_coords == 0) return;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = lane; j < torsions; j += WIDTH) {
        float cosine;
        float sine = sincos(best[7 + j], &cosine);
        trig[j] = (float2)(cosine, sine);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lane; i < atoms; i += WIDTH) {
        float3 point = transform_atom(i, base, membership, axes, unit_axes, trig, best
#ifdef SHOAL_FLEX
                                      , ligand_atoms
#endif
#if MAX_TORSIONS > WIDTH
                                      , atoms, torsions
#endif
        );
        output_coords[pose * atoms + i] = (float4)(point, 0);
    }
}
