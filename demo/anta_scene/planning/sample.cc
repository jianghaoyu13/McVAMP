// Batch FK and sphere checks. Input arrays are packed by reach.py.
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <thread>
#include <vector>

using Vec = Eigen::Vector3d;
using Pose = Eigen::Isometry3d;
using Point = Eigen::Map<const Vec>;

struct Triangle {
    Vec a, b, c;
    bool hit(const Vec& p, double r2) const {
        Vec n = (b-a).cross(c-a);
        double h = n.dot(p-a);
        if (h*h > r2*n.squaredNorm()) return false;
        // Projection inside the triangle, or within radius of a boundary edge.
        bool inside = n.squaredNorm() > 0;
        auto edge = [&](const Vec& start, const Vec& end) {
            Vec d = end-start, v = p-start;
            if (n.dot(d.cross(v)) < 0) inside = false;
            double t = std::clamp(v.dot(d)/std::max(1e-30, d.squaredNorm()), 0., 1.);
            return (v-t*d).squaredNorm() <= r2;
        };
        return edge(a,b) || edge(b,c) || edge(c,a) || inside;
    }
};

struct Surface {
    struct Node {
        Eigen::AlignedBox3d box;
        int begin, end, left = -1, right = -1;
    };
    std::vector<Triangle> faces;
    std::vector<Node> nodes;

    int build(int begin, int end) {
        int index = nodes.size();
        Node node{{}, begin, end};
        for (int i=begin; i<end; ++i) {
            auto& f = faces[i];
            node.box.extend(f.a).extend(f.b).extend(f.c);
        }
        nodes.push_back(node);
        if (end-begin > 8) {
            int axis, mid = (begin+end)/2;
            node.box.sizes().maxCoeff(&axis);
            auto key = [axis](const Triangle& f){ return f.a[axis]+f.b[axis]+f.c[axis]; };
            std::nth_element(faces.begin()+begin, faces.begin()+mid, faces.begin()+end,
                [&](const Triangle& a, const Triangle& b){ return key(a)<key(b); });
            int left = build(begin,mid), right = build(mid,end);
            nodes[index].left = left;
            nodes[index].right = right;
        }
        return index;
    }

    Surface(const double* t, int count) {
        faces.reserve(count);
        for (int i=0; i<count; ++i, t+=9)
            faces.push_back({Point(t),Point(t+3),Point(t+6)});
        build(0,count);
    }

    bool hit(const Vec& p, double r2, int index=0) const {
        const Node& n = nodes[index];
        if (n.box.squaredExteriorDistance(p) > r2) return false;
        if (n.left >= 0) return hit(p,r2,n.left) || hit(p,r2,n.right);
        for (int i=n.begin; i<n.end; ++i)
            if (faces[i].hit(p,r2)) return true;
        return false;
    }
};

static void check(int count, const double* q, const double* joints,
        const double* spheres, int nballs, const double* palms, const int* pairs, int npairs,
        const Surface* scenes, int nscenes, double* tcp, unsigned char* flags) {
    std::array<Pose,21> origin;
    for (int j=0; j<=20; ++j)
        origin[j].matrix() = Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(joints+20*j+4);

    auto worker = [&](int begin, int end) {
        std::array<Pose,21> pose;
        std::vector<Vec> centers(nballs);
        pose[0] = origin[0];
        for (int row=begin; row<end; ++row) {
            for (int j=1; j<=20; ++j) {
                const double* joint = joints+20*j;
                pose[j] = pose[int(joint[0])] * origin[j];
                pose[j].rotate(Eigen::AngleAxisd(q[row*20+j-1],Point(joint+1)));
            }
            for (int s=0; s<2; ++s) {
                const double* palm = palms+4*s;
                Eigen::Map<Vec> out(tcp+row*6+3*s);
                out = pose[int(palm[0])] * Point(palm+1);
            }
            bool blocked = false;
            for (int i=0; i<nballs; ++i) {
                const double* ball = spheres+5*i;
                centers[i] = pose[int(ball[0])] * Point(ball+1);
                if (ball[0] != 0 && centers[i].z() <= ball[4]) blocked = true;
            }
            for (int k=0; !blocked && k<npairs; ++k) {
                int i=pairs[2*k], j=pairs[2*k+1];
                double r = spheres[5*i+4]+spheres[5*j+4];
                blocked = (centers[i]-centers[j]).squaredNorm() <= r*r;
            }
            flags[row] = 0;
            if (blocked) continue;
            for (int s=0; s<nscenes; ++s) {
                // Static chassis checked separately once in Python.
                bool clear = true;
                for (int i=0; i<nballs && clear; ++i) {
                    const double* ball = spheres+5*i;
                    if (ball[0] != 0) clear = !scenes[s].hit(centers[i],ball[4]*ball[4]);
                }
                if (clear) flags[row] |= (1<<s);
            }
        }
    };
    if (count < 2048) {
        worker(0, count);
        return;
    }
    constexpr int workers = 6;
    std::vector<std::thread> threads;
    for (int i=0; i<workers; ++i)
        threads.emplace_back(worker, count*i/workers, count*(i+1)/workers);
    for (auto& t : threads) t.join();
}

extern "C" void sample(int count, const double* q, const double* joints,
        const double* spheres, int nballs, const double* palms, const int* pairs, int npairs,
        const double* yellow, int ny, const double* grey, int ng,
        double* tcp, unsigned char* flags) {
    const Surface scenes[] = {{yellow,ny},{grey,ng}};
    check(count, q, joints, spheres, nballs, palms, pairs, npairs, scenes, 2, tcp, flags);
}

// A plan checks many short edges against one immutable triangle hierarchy.
extern "C" Surface* build_site(const double* t, int n) { return new Surface(t, n); }
extern "C" void free_site(Surface* site) { delete site; }

extern "C" void check_path(int count, const double* q, const double* joints,
        const double* spheres, int nballs, const double* palms, const int* pairs, int npairs,
        const Surface* site, double* tcp, unsigned char* flags) {
    check(count, q, joints, spheres, nballs, palms, pairs, npairs, site, 1, tcp, flags);
}
