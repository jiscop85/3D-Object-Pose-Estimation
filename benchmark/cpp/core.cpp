// Hot loops of the benchmark: a z-buffer rasteriser and nearest-neighbour search. C ABI, loaded with ctypes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
constexpr double kNear = 1e-3;

struct Projected {
  double x, y, inv_z;
};

// Which side of the line a-b the point is on. The end points are always taken in the same order, so that two triangles
// sharing an edge get exactly opposite values and a pixel on the edge cannot be missed by both through rounding.
double edge(const Projected& a, const Projected& b, double x, double y) {
  const bool swap = b.x < a.x || (b.x == a.x && b.y < a.y);
  const Projected &p = swap ? b : a, &q = swap ? a : b;
  const double e = (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x);
  return swap ? -e : e;
}
}  // namespace

extern "C" {

// Draws triangles into an existing z-buffer. Vertices are in the camera frame (OpenCV axes, metres); pixel (x, y) has
// its centre at integer coordinates. depth: +inf where empty. id: value written where a triangle wins, face index in
// face_id. Triangles that reach behind the near plane are skipped.
void pb_rasterize(const double* vertices, const int32_t* faces, int32_t n_faces, const double* k, int32_t width,
                  int32_t height, int32_t id, float* depth, int32_t* object_id, int32_t* face_id) {
  const double fx = k[0], fy = k[1], cx = k[2], cy = k[3];
  for (int32_t f = 0; f < n_faces; ++f) {
    Projected p[3];
    bool visible = true;
    for (int c = 0; c < 3; ++c) {
      const double* v = vertices + 3 * faces[3 * f + c];
      if (v[2] < kNear) {
        visible = false;
        break;
      }
      p[c] = {fx * v[0] / v[2] + cx, fy * v[1] / v[2] + cy, 1.0 / v[2]};
    }
    if (!visible) continue;
    const double area = edge(p[0], p[1], p[2].x, p[2].y);
    if (std::abs(area) < 1e-12) continue;
    const auto [min_x, max_x] = std::minmax({p[0].x, p[1].x, p[2].x});
    const auto [min_y, max_y] = std::minmax({p[0].y, p[1].y, p[2].y});
    const int x0 = static_cast<int>(std::ceil(std::max(min_x, 0.0)));
    const int y0 = static_cast<int>(std::ceil(std::max(min_y, 0.0)));
    const int x1 = static_cast<int>(std::floor(std::min(max_x, width - 1.0)));
    const int y1 = static_cast<int>(std::floor(std::min(max_y, height - 1.0)));
    for (int y = y0; y <= y1; ++y) {
      for (int x = x0; x <= x1; ++x) {
        const double a = edge(p[1], p[2], x, y) / area;
        const double b = edge(p[2], p[0], x, y) / area;
        const double c = edge(p[0], p[1], x, y) / area;
        if (a < 0 || b < 0 || c < 0) continue;
        const float z = static_cast<float>(1.0 / (a * p[0].inv_z + b * p[1].inv_z + c * p[2].inv_z));
        const int64_t i = static_cast<int64_t>(y) * width + x;
        if (z < depth[i]) {
          depth[i] = z;
          object_id[i] = id;
          face_id[i] = f;
        }
      }
    }
  }
}

// For every query point: distance to, and index of, the closest reference point.
void pb_nearest(const double* query, int32_t n_query, const double* reference, int32_t n_reference, double* distance,
                int32_t* index) {
  std::vector<double> rx(n_reference), ry(n_reference), rz(n_reference);
  for (int32_t j = 0; j < n_reference; ++j) {
    rx[j] = reference[3 * j];
    ry[j] = reference[3 * j + 1];
    rz[j] = reference[3 * j + 2];
  }
  for (int32_t i = 0; i < n_query; ++i) {
    double best = std::numeric_limits<double>::infinity();
    int32_t best_j = -1;
    for (int32_t j = 0; j < n_reference; ++j) {
      const double dx = query[3 * i] - rx[j], dy = query[3 * i + 1] - ry[j], dz = query[3 * i + 2] - rz[j];
      const double d = dx * dx + dy * dy + dz * dz;
      if (d < best) {
        best = d;
        best_j = j;
      }
    }
    distance[i] = std::sqrt(best);
    index[i] = best_j;
  }
}
}
