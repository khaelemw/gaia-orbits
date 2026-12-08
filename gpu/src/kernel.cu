// One thread per trial: the per-transit normal equations of the orbit's
// four Thiele-Innes columns, then the fall b' G^-1 b by Cholesky.
// KEPLER_FLOAT selects a single-precision Kepler solve (sums stay double).
#define NF 15
#ifdef FIRST_ORDER
#define NF1 18
#else
#define NF1 0
#endif
#define NP 5
#define TWO_PI 6.283185307179586

#ifdef KEPLER_FLOAT
__device__ __forceinline__ void orbit(double md, double e, double root, double* x, double* y, double* xd, double* yd) {
    float m = (float)md, ef = (float)e;
    float sign = m < 0.f ? -1.f : 1.f;
    m = fabsf(m);
    float E = fminf(m + 0.85f * ef, 3.14159265f);
    float s, c;
    for (int i = 0; i < 3; i++) {
        sincosf(E, &s, &c);
        float f = E - ef * s - m, f1 = 1.f - ef * c, f2 = ef * s;
        E += -f / (f1 - 0.5f * f * f2 / f1);
    }
    sincosf(E, &s, &c);
    float de = 1.f / (1.f - ef * c);
    *x = (double)c - e;
    *y = root * (double)(sign * s);
    *xd = -(double)(sign * s * de);
    *yd = root * (double)(c * de);
}
#else
__device__ __forceinline__ void orbit(double m, double e, double root, double* x, double* y, double* xd, double* yd) {
    double sign = m < 0.0 ? -1.0 : 1.0;
    m = fabs(m);
    double E = fmin(m + 0.85 * e, 3.141592653589793);
    double s, c;
    sincos(E, &s, &c);
    for (int i = 0; i < 2; i++) {
        double f = E - e * s - m, f1 = 1.0 - e * c, f2 = e * s;
        E += -f / (f1 - 0.5 * f * f2 / f1);
        sincos(E, &s, &c);
    }
    for (int i = 0; i < 2; i++) {
        double f = E - e * s - m, f1 = 1.0 - e * c, f2 = e * s;
        double d = -f / (f1 - 0.5 * f * f2 / f1);
        E += d;
        double d2 = d * d;
        double sd = d * (1.0 - d2 / 6.0 * (1.0 - d2 / 20.0 * (1.0 - d2 / 42.0)));
        double cd = 1.0 - d2 / 2.0 * (1.0 - d2 / 12.0 * (1.0 - d2 / 30.0 * (1.0 - d2 / 56.0)));
        double s2 = s * cd + c * sd;
        c = c * cd - s * sd;
        s = s2;
    }
    double de = 1.0 / (1.0 - e * c);
    *x = c - e;
    *y = root * sign * s;
    *xd = -sign * s * de;
    *yd = root * c * de;
}
#endif

extern "C" __global__ void scan(
    const double* __restrict__ sums, const double* __restrict__ times, int T,
    const double* __restrict__ periods, long long trials,
    const double* __restrict__ eccs, const int* __restrict__ phases, const int* __restrict__ offsets,
    int ne, int per_period, double reference, double guard, double* __restrict__ out)
{
    extern __shared__ double sh[];
    for (int i = threadIdx.x; i < (NF + NF1) * T; i += blockDim.x) sh[i] = sums[i];
    for (int i = threadIdx.x; i < T; i += blockDim.x) sh[(NF + NF1) * T + i] = times[i];
    __syncthreads();
    long long id = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (id >= trials) return;
    int pi = (int)(id / per_period);
    int k = (int)(id % per_period);
    int ei = 0;
    while (ei + 1 < ne && offsets[ei + 1] <= k) ei++;
    int j = k - offsets[ei];
    double P = periods[pi], e = eccs[ei];
    double tp = P * ((double)j / (double)phases[ei]) + reference;
    double root = sqrt((1.0 - e) * (1.0 + e));
    double g[10], b[4], qc[NP][4];
    for (int i = 0; i < 10; i++) g[i] = 0.0;
    for (int i = 0; i < 4; i++) b[i] = 0.0;
    for (int r = 0; r < NP; r++) for (int i = 0; i < 4; i++) qc[r][i] = 0.0;
    const double* tt = sh + (NF + NF1) * T;
    const double rate = TWO_PI / P;
    for (int t = 0; t < T; t++) {
        double d = tt[t] - tp;
        double rest = fma(-rint(d / P), P, d);
        double x, y, xd, yd;
        orbit(TWO_PI * (rest / P), e, root, &x, &y, &xd, &yd);
        double uu = sh[t], uv = sh[T + t], vv = sh[2 * T + t], ur = sh[3 * T + t], vr = sh[4 * T + t];
#ifdef FIRST_ORDER
        xd *= rate; yd *= rate;
        const double* s1 = sh + NF * T;
        double uu1 = s1[t], uv1 = s1[T + t], vv1 = s1[2 * T + t];
        double uu2 = s1[3 * T + t], uv2 = s1[4 * T + t], vv2 = s1[5 * T + t];
        double ur1 = s1[6 * T + t], vr1 = s1[7 * T + t];
        double xx0 = x * x, xx1 = 2.0 * x * xd, xx2 = xd * xd;
        double xy0 = x * y, xy1 = x * yd + xd * y, xy2 = xd * yd;
        double yy0 = y * y, yy1 = 2.0 * y * yd, yy2 = yd * yd;
#define D(p, w) (p##0 * w + p##1 * w##1 + p##2 * w##2)
        g[0] += D(xx, vv); g[1] += D(xx, uv); g[2] += D(xy, vv); g[3] += D(xy, uv); g[4] += D(xx, uu);
        g[5] += D(xy, uv); g[6] += D(xy, uu); g[7] += D(yy, vv); g[8] += D(yy, uv); g[9] += D(yy, uu);
        b[0] += x * vr + xd * vr1; b[1] += x * ur + xd * ur1; b[2] += y * vr + yd * vr1; b[3] += y * ur + yd * ur1;
        for (int r = 0; r < NP; r++) {
            double qu = sh[(5 + r) * T + t], qv = sh[(5 + NP + r) * T + t];
            double qu1 = s1[(8 + r) * T + t], qv1 = s1[(8 + NP + r) * T + t];
            qc[r][0] += x * qv + xd * qv1; qc[r][1] += x * qu + xd * qu1; qc[r][2] += y * qv + yd * qv1; qc[r][3] += y * qu + yd * qu1;
        }
#else
        double xx = x * x, xy = x * y, yy = y * y;
        g[0] += xx * vv; g[1] += xx * uv; g[2] += xy * vv; g[3] += xy * uv; g[4] += xx * uu;
        g[5] += xy * uv; g[6] += xy * uu; g[7] += yy * vv; g[8] += yy * uv; g[9] += yy * uu;
        b[0] += x * vr; b[1] += x * ur; b[2] += y * vr; b[3] += y * ur;
        for (int r = 0; r < NP; r++) {
            double qu = sh[(5 + r) * T + t], qv = sh[(5 + NP + r) * T + t];
            qc[r][0] += x * qv; qc[r][1] += x * qu; qc[r][2] += y * qv; qc[r][3] += y * qu;
        }
#endif
    }
    const int idx[4][4] = {{0, 1, 2, 3}, {1, 4, 5, 6}, {2, 5, 7, 8}, {3, 6, 8, 9}};
    double a[4][4], l[4][4], z[4];
    for (int i = 0; i < 4; i++)
        for (int jj = 0; jj <= i; jj++) {
            double v = g[idx[i][jj]];
            for (int r = 0; r < NP; r++) v -= qc[r][i] * qc[r][jj];
            a[i][jj] = v;
        }
    double fall = 0.0;
    for (int i = 0; i < 4; i++) {
        for (int jj = 0; jj <= i; jj++) {
            double v = a[i][jj];
            for (int kk = 0; kk < jj; kk++) v -= l[i][kk] * l[jj][kk];
            if (i == jj) {
                if (!(v > guard * a[i][i])) { out[id] = nan(""); return; }
                l[i][i] = sqrt(v);
            } else {
                l[i][jj] = v / l[jj][jj];
            }
        }
        double w = b[i];
        for (int kk = 0; kk < i; kk++) w -= l[i][kk] * z[kk];
        z[i] = w / l[i][i];
        fall += z[i] * z[i];
    }
    out[id] = fall;
}
