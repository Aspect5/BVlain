#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Point = std::array<double, 3>;

struct Atom {
  Point pos;
  double alpha, minimum, depth, coulomb, screen;
};

struct Neighbor {
  double d2;
  int atom;
  bool operator<(const Neighbor &b) const { return d2 < b.d2; }
};

static double distance2(const double *p, const Point &q) {
  const double x = p[0] - q[0], y = p[1] - q[1], z = p[2] - q[2];
  return (x * x + y * y) + z * z;
}

static double energy(const std::vector<Atom> &atoms, const Neighbor *nn,
                     int count) {
  double morse = 0, repulsion = 0;
  for (int i = 0; i < count; ++i) {
    const auto &a = atoms[nn[i].atom];
    const double r = std::sqrt(nn[i].d2);
    if (std::isfinite(a.coulomb) && a.coulomb != 0 && std::isfinite(a.screen)) {
      if (r == 0) return std::numeric_limits<double>::max();
      const double c = a.coulomb * (1 / r) * std::erfc(r / a.screen);
      if (std::isfinite(c)) repulsion += c;
    }
    if (std::isfinite(a.alpha) && std::isfinite(a.minimum) &&
        std::isfinite(a.depth)) {
      const double s = std::exp(a.alpha * (a.minimum - r)) - 1;
      const double m = a.depth * (s * s - 1) / 2;
      if (std::isfinite(m))
        morse += m;
      else if (std::isinf(m))
        morse += std::signbit(m) ? -std::numeric_limits<double>::max()
                                 : std::numeric_limits<double>::max();
    }
  }
  return morse + repulsion;
}

// The mesh is ordered by z. Cull whole rows against a segment before testing
// voxels.
static py::tuple field(Array sites, int nz, Array params, double cutoff,
                       int k) {
  if (sites.ndim() != 2 || sites.shape(1) != 3 || params.ndim() != 2 ||
      params.shape(1) != 8 || nz < 2 || sites.shape(0) % nz || k < 1 ||
      !(cutoff > 0))
    throw std::invalid_argument("invalid mesh or atom parameters");
  const auto n = sites.shape(0);
  const auto p = params.unchecked<2>();
  std::vector<Atom> atoms;
  for (py::ssize_t i = 0; i < params.shape(0); i++)
    atoms.push_back({{p(i, 0), p(i, 1), p(i, 2)},
                     p(i, 3),
                     p(i, 4),
                     p(i, 5),
                     p(i, 6),
                     p(i, 7)});
  py::array_t<double> output(n);
  py::array_t<int> counts(n);
  auto *dst = output.mutable_data();
  auto *number = counts.mutable_data();
  auto *src = sites.data();
  const double c2 = cutoff * cutoff;
  std::vector<unsigned char> tied(n);
  {
    py::gil_scoped_release release;
#pragma omp parallel num_threads(2)
    {
      std::vector<int> row;
      std::vector<Neighbor> nn;
      nn.reserve(256);
#pragma omp for schedule(static)
      for (py::ssize_t start = 0; start < n; start += nz) {
        const double *first = src + 3 * start, *last = first + 3 * (nz - 1);
        Point d;
        for (int j = 0; j < 3; ++j) d[j] = last[j] - first[j];
        const double len2 =
            std::inner_product(d.begin(), d.end(), d.begin(), 0.);
        row.clear();
        for (int a = 0; a < static_cast<int>(atoms.size()); a++) {
          const Point &q = atoms[a].pos;
          double dot = 0;
          for (int j = 0; j < 3; ++j) dot += (q[j] - first[j]) * d[j];
          const double t = len2 > 0 ? std::clamp(dot / len2, 0., 1.) : 0;
          Point closest;
          for (int j = 0; j < 3; ++j) closest[j] = first[j] + t * d[j];
          if (distance2(q.data(), closest) <= c2 + 1e-8) row.push_back(a);
        }
        for (py::ssize_t i = start; i < start + nz; ++i) {
          nn.clear();
          for (int a : row) {
            const auto d2 = distance2(src + 3 * i, atoms[a].pos);
            if (d2 < c2) nn.push_back({d2, a});
          }
          number[i] = static_cast<int>(nn.size());
          if (number[i] > k) {
            std::nth_element(nn.begin(), nn.begin() + k, nn.end());
            auto kth = std::max_element(nn.begin(), nn.begin() + k);
            tied[i] = nn[k].d2 - kth->d2 < 1e-11;
          }
          dst[i] = energy(atoms, nn.data(), std::min(number[i], k));
        }
      }
    }
  }
  std::vector<py::ssize_t> redo;
  for (py::ssize_t i = 0; i < n; ++i)
    if (tied[i]) redo.push_back(i);
  return py::make_tuple(output, counts, redo);
}

using Shift = std::array<int, 3>;
#ifdef __SIZEOF_INT128__
using Wide = __int128_t;
#else
using Wide = long long;
#endif
constexpr Shift zero{0, 0, 0};

static Shift operator+(Shift a, Shift b) {
  for (int i = 0; i < 3; i++) a[i] += b[i];
  return a;
}

static Shift operator-(Shift a, Shift b) {
  for (int i = 0; i < 3; i++) a[i] -= b[i];
  return a;
}

struct Basis {
  Shift a{}, b{};
  int rank = 0;
  // mod2 reproduces translations between replicas in a doubled cell.
  void insert(Shift shift, bool mod2) {
    if (rank == 3 || shift == zero) return;
    if (mod2)
      for (auto &x : shift) x &= 1;
    if (shift == zero) return;
    if (rank == 0) {
      a = shift;
      rank = 1;
      return;
    }
    auto nonzero = [mod2](Wide v) { return mod2 ? (v & 1) != 0 : v != 0; };
    Wide determinant = 0;
    for (int i = 0; i < 3; i++) {
      int j = (i + 1) % 3, k = (i + 2) % 3;
      Wide minor = Wide(a[j]) * shift[k] - Wide(a[k]) * shift[j];
      if (rank == 1 && nonzero(minor)) {
        b = shift;
        rank = 2;
        return;
      }
      determinant += minor * b[i];
    }
    if (rank == 2 && nonzero(determinant)) rank = 3;
  }
};

struct Node {
  int parent = -1, size = 1;
  Shift offset{};  // Cell of this voxel relative to its parent.
  Basis cycles{};
};

class Components {
  std::vector<Node> nodes;
  const bool mod2;

  int find(int i) {
    Node &node = nodes[i];
    if (node.parent != i) {
      int old = node.parent;
      node.parent = find(old);
      node.offset = node.offset + nodes[old].offset;
    }
    return node.parent;
  }

 public:
  Components(int n, bool parity) : nodes(n), mod2(parity) {}
  void activate(int i) { nodes[i].parent = i; }
  bool active(int i) const { return nodes[i].parent >= 0; }

  int join(int i, int j, Shift delta) {
    int a = find(i), b = find(j);
    Shift diff = nodes[i].offset + delta - nodes[j].offset;
    if (a == b) {
      nodes[a].cycles.insert(diff, mod2);
    } else {
      if (nodes[a].size < nodes[b].size) {
        std::swap(a, b);
        diff = zero - diff;
      }
      nodes[b].parent = a;
      nodes[b].offset = diff;
      nodes[a].size += nodes[b].size;
      auto &basis = nodes[a].cycles;
      const auto &other = nodes[b].cycles;
      if (other.rank == 3)
        basis = other;
      else {
        if (other.rank >= 1) basis.insert(other.a, mod2);
        if (other.rank >= 2) basis.insert(other.b, mod2);
      }
    }
    return nodes[a].cycles.rank;
  }
};

static std::array<double, 3> barriers(Array field, double limit, bool mod2,
                                      int connectivity) {
  if (field.ndim() != 3 || field.size() > std::numeric_limits<int>::max() / 8 ||
      field.shape(0) < 2 || field.shape(1) < 2 || field.shape(2) < 2 ||
      (connectivity != 6 && connectivity != 26))
    throw std::invalid_argument("expected a 3D grid and 6 or 26 neighbors");
  const Shift shape{int(field.shape(0)), int(field.shape(1)),
                    int(field.shape(2))};
  const int n = static_cast<int>(field.size());
  const auto *data = field.data();
  py::gil_scoped_release release;
  double inf = std::numeric_limits<double>::infinity();
  std::array<double, 3> result{inf, inf, inf};
  double low = *std::min_element(data, data + n);
  std::vector<int> order;
  for (int i = 0; i < n; i++) {
    if (!std::isfinite(data[i])) throw std::invalid_argument("non-finite BVSE");
    if (data[i] - low <= limit) order.push_back(i);
  }
  std::sort(order.begin(), order.end(),
            [data](int i, int j) { return data[i] < data[j]; });
  Components components(n, mod2);
  int best = 0;
  std::vector<Shift> offsets;
  for (int i = -1; i <= 1; i++)
    for (int j = -1; j <= 1; j++)
      for (int k = -1; k <= 1; k++) {
        int l1 = std::abs(i) + std::abs(j) + std::abs(k);
        if (l1 == 1 || (l1 && connectivity == 26)) offsets.push_back({i, j, k});
      }
  for (int i : order) {
    components.activate(i);
    Shift position{i / shape[2] / shape[1], (i / shape[2]) % shape[1],
                   i % shape[2]};
    for (Shift delta : offsets) {
      Shift q = position + delta, translation{};
      for (int d = 0; d < 3; d++) {
        if (q[d] < 0) {
          q[d] += shape[d];
          translation[d] = -1;
        } else if (q[d] >= shape[d]) {
          q[d] -= shape[d];
          translation[d] = 1;
        }
      }
      int j = (q[0] * shape[1] + q[1]) * shape[2] + q[2];
      if (!components.active(j)) continue;
      int rank = components.join(i, j, translation);
      while (best < rank) result[best++] = data[i] - low;
      if (best == 3) return result;
    }
  }
  return result;
}

PYBIND11_MODULE(_bvfast, m) {
  m.def("field", &field);
  m.def("barriers", &barriers);
}
