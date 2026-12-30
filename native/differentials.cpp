#include "differentials.h"
#include "attach.h"
#include "beam_phase.h"
#include "phase_core.h"
#include "polarization.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace optomech::field {
namespace {
using namespace om::transport;
using Key = physics::I;
Key key(I id, I path) { return id * modulus + path; }
Key optical_key(const Hit& h) { return key(2*h.id+h.copy,h.optical_path); }
I id_of(const Ray& r, std::size_t i) { return r.id < 0 ? I(i) : r.id; }

struct LaunchRow {
    const Source* source = nullptr;
    const Ray* ray = nullptr;
    bool polarized = false;
};

// The same scene tables are borrowed by all four traces. Reconstruct launch
// polarization from the perturbed direction, including the automatic copies.
std::vector<Ray> neighbours(const Scene& scene, const std::vector<LaunchRow>& rows, int role) {
    Scene local;
    local.rays.reserve(rows.size());
    std::vector<bool> selected;
    if (scene.polarized) selected.resize(rows.size());
    for (const auto& row : rows) local.rays.push_back(*row.ray);
    for (const auto& src : scene.sources) {
        if (src.wave) launch_rays(src, local.rays.data() + src.first_ray, role);
        if (!scene.polarized) continue;
        auto& s = local.sources.emplace_back();
        s.first_ray = src.first_ray;
        s.count = src.count;
        s.axis = src.axis;
        s.polarization = src.polarization;
        selected[s.first_ray] = rows[s.first_ray].polarized;
        if (!src.wave && !src.polarization && selected[s.first_ray])
            for (auto j = s.first_ray; j < s.first_ray+s.count; ++j)
                local.rays[j].power *= 2;
    }
    if (scene.polarized) polarize_launch(local, selected);
    return std::move(local.rays);
}

struct Offsets {
    std::array<Vec,4> pos, dir;
    unsigned mask = 0;

    int foci(const WaveStep& step, double curvature) const {
        if (mask != 15 || !std::isfinite(step.distance)) return 0;
        return int(phase::foci(
            [&](int i, int k) { return (i == 4 ? step.pos : pos[i])[k]; },
            [&](int i, int k) { return (i == 4 ? step.dir : dir[i])[k]; },
            [&](int) { return step.distance; }, 4, [](int k) { return k; },
            [&](int) { return curvature; }, eps_position, eps_direction, focus_eps));
    }
};

struct Turn {
    Vec axis{}, incident{};
    bool reflected = false;
    int reflections = 0, splits = 0, foci = 0;
};

void turns(const Result& main, const std::vector<LaunchRow>& launch, const std::vector<Offsets>& offsets,
           const std::vector<std::size_t>& steps,
           const std::unordered_map<Key,Crossing*>& hits, const Packed& packed) {
    std::unordered_map<Key, Turn> active;
    physics::View<const double,2> sf{packed.sf.data(), {I(packed.names.size()),physics::NF}};
    for (std::size_t i=0; i<steps.size(); ++i) {
        const auto& s = main.wave_steps[steps[i]];
        const auto& src = *launch[s.id].source;
        auto prev = active.find(key(s.id,s.path));
        Turn t;
        if (prev == active.end()) {
            t.axis = frame_from_axis(src.axis)[0];
        } else {
            t = prev->second;
            active.erase(prev);
            phase::carry_one(t.axis.data(), t.incident.data(), s.dir.data(), t.reflected, t.axis.data());
        }
        t.foci += offsets[i].foci(s, src.launch.curvature);
        auto detector = hits.find(key(s.id,s.next));
        if (s.recorded && detector != hits.end()) {
            auto& row = *detector->second;
            auto [x,y,z] = physics::local(row.hit->surface,t.axis[0],t.axis[1],t.axis[2],sf);
            row.frame = {x,y};
            row.reflections = t.reflections;
            row.splits = t.splits;
            row.foci = t.foci;
        }
        // Seed the carried axis of each outgoing branch. The direction of
        // a successor is available at its incoming step in bounce order.
        auto forward = [&](I next, bool reflected, bool split) {
            Turn turn = t;
            turn.incident = s.dir;
            turn.reflected = reflected;
            if (split) ++turn.splits;
            if (reflected) ++turn.reflections;
            if (next >= 0) active[key(s.id,next)] = turn;
        };
        if (s.continues) forward(s.next,s.reflected,false);
        for (std::size_t j=0; j<s.children; ++j)
            forward(main.wave_children[s.first_child+j],s.split || s.reflected,s.split);
    }
}
}

void launch_rays(const Source& s, om::transport::Ray* out, int role, std::size_t limit) {
    const auto frame = frame_from_axis(s.axis);
    const auto& l = s.launch;
    const auto count=std::min(limit,s.count);
    for (std::size_t j = 0; j < count; ++j) {
        Vec pos{l.pos[3*j],l.pos[3*j+1],l.pos[3*j+2]};
        Vec dir{l.dir[3*j],l.dir[3*j+1],l.dir[3*j+2]};
        if (role == 1 || role == 2) pos[role-1] += eps_position;
        if (role == 3 || role == 4) {
            dir[role-3] += eps_direction;
            dir[2] = std::sqrt(1 - (dir[0]*dir[0] + dir[1]*dir[1]));
        }
        auto& r = out[j];
        r.pos = world_vector(frame, pos);
        for (int a = 0; a < 3; ++a) r.pos[a] += s.position[a];
        r.dir = world_vector(frame, dir);
        r.power = s.power * l.weight[j];
        r.opl = l.opl[j];
    }
}

Groups differentials(const Scene& scene, const Result& main, std::size_t workers) {
    Groups groups;
    std::vector<LaunchRow> launch(scene.rays_launched);
    for (const auto& s : scene.sources)
        for (std::size_t j = 0; j < s.count; ++j) launch[s.first_ray+j].source = &s;
    for (std::size_t i = 0; i < scene.rays.size(); ++i) {
        const auto& r = scene.rays[i];
        if (r.copy) continue;
        auto& l = launch.at(id_of(r,i));
        l.ray = &r;
        l.polarized = scene.polarized && std::apply(physics::tracked, r.field);
    }
    for (const auto& h : main.hits) {
        const auto& l = launch.at(h.id);
        if (!l.source->wave) continue;
        auto& c = groups[{h.source,h.detector}].emplace_back();
        c.hit = &h;
        c.piece = h.optical_path;
        c.launch_power = l.source->power * l.source->launch.weight[h.id - l.source->first_ray];
        c.valid = true;
        if (l.polarized) {
            Jones j = detector_jones(h,scene.packed);
            double norm = std::hypot(std::abs(j[0]),std::abs(j[1]));
            if (norm > 0) c.pol = {j[0]/norm,j[1]/norm};
        }
    }
    if (groups.empty()) return groups;
    if (main.wave_steps.empty()) throw std::logic_error("Missing differential history");
    std::unordered_map<Key,Crossing*> hits;
    for (auto& [name, group] : groups)
        for (auto& c : group)
            if (!hits.emplace(key(c.hit->id,c.hit->path),&c).second)
                throw std::invalid_argument("Ambiguous field path at detector");

    Params params;
    params.workers = workers;
    params.min_child_power = scene.min_child_power;
    params.wave_history = true;
    params.decisions = &main.decisions;
    params.polarized = scene.polarized;
    // A detector crossing needs every ancestor of its launch, including
    // both Jones copies. Other launches cannot affect its Jacobian or phase.
    // Limit offset storage by actual step count, keeping split trees intact.
    std::vector<bool> needed(launch.size()),selected(launch.size());
    for (const auto& hit:hits) needed[hit.second->hit->id]=true;
    std::vector<std::size_t> counts(launch.size());
    for (const auto& step:main.wave_steps)
        if (needed[step.id]) ++counts[step.id];
    constexpr std::size_t capacity=(32u<<20)/sizeof(Offsets);
    for (std::size_t first=0;first<launch.size();) {
        std::size_t stop=first,rows=0;
        while (stop<launch.size() && (rows==0 || rows+counts[stop]<=capacity)) {
            selected[stop]=needed[stop];
            rows+=counts[stop++];
        }
        if (!rows) break;
        std::vector<std::size_t> steps;
        steps.reserve(rows);
        std::unordered_map<Key,std::size_t> slots;
        slots.reserve(rows);
        for (std::size_t i=0;i<main.wave_steps.size();++i) {
            const auto& step=main.wave_steps[i];
            if (!selected[step.id]) continue;
            if (!slots.emplace(key(step.id,step.path),steps.size()).second)
                throw std::invalid_argument("Ambiguous optical path in differential history");
            steps.push_back(i);
        }
        std::vector<Offsets> offsets(rows);
        for (int role=0; role<4; ++role) {
            auto other = trace(neighbours(scene,launch,role+1),scene.packed,params,&selected);
            if (other.ray_limit || other.stopped_at_bounce_limit)
                throw std::runtime_error("Differential trace exceeded ray or bounce limit");
            std::size_t next=0;
            for (const auto& s : other.wave_steps) {
                // A regular bundle visits exactly the same sequence in all
                // four traces. Rejoin by identity when a neighbour clips.
                std::size_t slot=next;
                if (slot==steps.size() || main.wave_steps[steps[slot]].id!=s.id ||
                    main.wave_steps[steps[slot]].path!=s.path) {
                    auto idx=slots.find(key(s.id,s.path));
                    if (idx==slots.end()) continue;
                    slot=idx->second;
                }
                next=slot+1;
                auto& o = offsets[slot];
                o.pos[role] = s.pos;
                o.dir[role] = s.dir;
                o.mask |= 1u << role;
            }
            // A differential can just miss a passive monitor on the central
            // path. Match arrivals by optical branch within each detector.
            std::unordered_map<I,std::unordered_map<Key,const Hit*>> found;
            for (const auto& h : other.hits) found[h.surface].emplace(optical_key(h),&h);
            const double epsilon = role < 2 ? eps_position : eps_direction;
            for (auto& [k, row] : hits) {
                if (!selected[row->hit->id]) continue;
                auto& arrivals = found[row->hit->surface];
                auto ref = arrivals.find(optical_key(*row->hit));
                if (ref == arrivals.end()) {
                    row->valid = false;
                    continue;
                }
                const auto& a = *row->hit;
                const auto& b = *ref->second;
                row->J[role] = (b.x-a.x)/epsilon;
                row->J[4+role] = (b.y-a.y)/epsilon;
                row->J[8+role] = (b.dir[0]-a.dir[0])/epsilon;
                row->J[12+role] = (b.dir[1]-a.dir[1])/epsilon;
            }
        }
        turns(main,launch,offsets,steps,hits,scene.packed);
        std::fill(selected.begin()+first,selected.begin()+stop,false);
        first=stop;
    }
    return groups;
}

void apply_phase(const Launch& launch, const Source&, Beam& beam, const std::vector<Matrix>& matrices,
                 const std::vector<Neighbours>& arrivals) {
    const auto n = beam.rows.size();
    if (n == 0) return;
    if (matrices.size() != n || arrivals.size() != n)
        throw std::logic_error("Inconsistent beamlet phase arrays");
    std::vector<int> turns(n);
    std::vector<I> order(n);
    std::vector<std::int8_t> signs(n);
    double brightest = -1;
    int reference = 0;
    const bool polarized = std::any_of(beam.rows.begin(), beam.rows.end(),
        [](const auto& b) { return b.row->pol != Jones{}; });
    const bool has_foci = std::any_of(beam.rows.begin(), beam.rows.end(),
        [](const auto& b) { return b.row->foci != 0; });
    const double angle = launch.angle ? 2*std::atan(launch.z_waist*2/(beam.k*beam.width*beam.width)) : 0.;
    for (std::size_t i=0; i<n; ++i) {
        auto& b = beam.rows[i];
        const auto& row = *b.row;
        if (b.c == Complex{}) continue;
        const Matrix& m = matrices[i];
        Matrix turn = row.reflections
            ? phase::turned(m,row.frame[0],row.frame[1],row.reflections%2 != 0) : m;
        if (row.reflections) {
            turns[i] = phase::reflection_turn(m,turn,row.reflections,row.splits,!polarized);
            if (turns[i] == phase::invalid_turn) continue;
        }
        const double magnitude = std::abs(b.c);
        if (magnitude > brightest) {
            brightest = magnitude;
            reference = turns[i];
        }
        if (has_foci && phase::focus_flip(turn,row.foci*phase::pi + angle)) b.c = -b.c;
    }
    for (std::size_t i=0; i<n; ++i) {
        auto& c = beam.rows[i].c;
        if (turns[i] != phase::invalid_turn) c = phase::rotate(c,turns[i]-reference);
    }

    std::iota(order.begin(),order.end(),0);
    auto c = [&](I i) { return beam.rows[i].c; };
    std::stable_sort(order.begin(),order.end(),[&](I i,I j) { return std::abs(c(i)) > std::abs(c(j)); });
    phase::arrival_signs(n,arrivals[0].size(),[&](I i,I j) { return arrivals[i][j]; },c,
        [&](I i) { return order[i]; },[&](I i) -> std::int8_t& { return signs[i]; });
    for (std::size_t i=0; i<n; ++i)
        if (signs[i] < 0) beam.rows[i].c = -beam.rows[i].c;
}
} // namespace optomech::field

namespace optomech::phase {
int reflection_turn(const Matrix& m, const Matrix& turn, int reflections, int splits, bool fixed) {
    auto ratio = om::divide(field::sqrt_det(turn),field::sqrt_det(m));
    if (!std::isfinite(std::abs(ratio))) return invalid_turn;
    int q = int(std::nearbyint(std::arg(ratio)/(pi/2)));
    return ((fixed ? 2*(reflections%2)-splits%4 : 0) - q + 8)&3;
}

// Unwrap det(M) about the phase accumulated through the line foci. Close
// to a window edge the detector may itself lie at a focus, so keep sqrt_det.
bool focus_flip(const Matrix& turn, double centre) {
    const Complex det = turn[0]*turn[3]-turn[1]*turn[2];
    double angle = std::arg(det);
    angle += 2*pi*std::nearbyint((centre-angle)/(2*pi));
    return std::isfinite(std::abs(det)) && det != Complex{} &&
           std::abs(angle-centre) < pi-focus_margin &&
           std::cos(angle/2 - std::arg(field::sqrt_det(turn))) < 0;
}
}
