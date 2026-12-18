#include <algorithm>
#include <cmath>
#include <limits>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

// xyz are world axes. Flat storage follows SimpleITK's numpy order [z,y,x].
template<class Visit>
double walk(const double* ray, const double* origin, const double* spacing,
            int n, Visit visit) {
    double start = 0, end = 1, p[3], d[3], length2 = 0;
    for (int a=0; a<3; ++a) {
        p[a] = (ray[a]-origin[a])/spacing[a];
        double delta = ray[a+3]-ray[a];
        length2 += delta*delta;
        d[a] = delta/spacing[a];
        if (std::abs(d[a]) < 1e-12) {
            if (p[a] < 0 || p[a] >= n) return 0;
            d[a] = 0;
            continue;
        }
        double l = -p[a]/d[a], h = (n-p[a])/d[a];
        start = std::max(start, std::min(l,h));
        end = std::min(end, std::max(l,h));
    }
    if (end <= start) return 0;
    double length = std::sqrt(length2);
    int cell[3], step[3];
    double next[3], inc[3];
    for (int a=0; a<3; ++a) {
        double entry = p[a]+start*d[a];
        cell[a] = int(d[a]<0 ? std::ceil(entry)-1 : std::floor(entry));
        cell[a] = std::max(0,std::min(cell[a],n-1));
        step[a] = d[a]>0 ? 1 : -1;
        next[a] = d[a] ? (cell[a]+(d[a]>0)-p[a])/d[a] : std::numeric_limits<double>::infinity();
        inc[a] = d[a] ? std::abs(1/d[a]) : next[a];
    }
    double t = start;
    while (t < end) {
        double stop = std::min(end,std::min(next[0],std::min(next[1],next[2])));
        if (stop-t > 1e-13)
            visit((cell[2]*n+cell[1])*n+cell[0], (stop-t)*length);
        if (stop >= end) break;
        // Advance all tied axes at edges/corners. No zero-length neighbors.
        for (int a=0; a<3; ++a) if (next[a] <= stop+1e-13) {
            cell[a] += step[a];
            if (cell[a]<0 || cell[a]>=n) return (end-start)*length;
            next[a] += inc[a];
        }
        t = stop;
    }
    return (end-start)*length;
}

// Each voxel stores the smallest measured integral among the rays crossing it.
// The mask for any threshold e is then simply minimum > e.
EXPORT void carve(int n, const double* origin, const double* spacing, int count,
                  const double* rays, const float* values, float* minimum,
                  double* lengths) {
    for (int i=0; i<count; ++i) {
        lengths[i] = walk(rays+6*i, origin, spacing, n, [&](int j,double){
            minimum[j] = std::min(minimum[j],values[i]);
        });
    }
}

// Revisit non-empty rays just once for all thresholds, in physical mm.
EXPORT void depth(int n, const double* origin, const double* spacing, int count,
                  const double* rays, const float* values, const float* minimum,
                  int nt, const float* thresholds, double* excluded) {
    #pragma omp parallel for schedule(dynamic,256) num_threads(6)
    for (int i=0; i<count; ++i) {
        if (values[i]<=thresholds[0]) continue;
        walk(rays+6*i, origin, spacing, n, [&](int j,double mm){
            float v=minimum[j];
            if (v>thresholds[nt-1]) return;
            for (int k=0; k<nt && thresholds[k]<values[i]; ++k)
                if (v<=thresholds[k]) excluded[i*nt+k]+=mm;
        });
    }
}
