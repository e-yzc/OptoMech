#include "tracing/geometric.h"
#include "scene/physical_scene.h"
#include "reports/report.h"
#include "sequential/prescription.h"
#include "tracing/launch_batches.h"
#include "wave/irradiance.h"
#include <charconv>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace optomech {
namespace {
using namespace physics;

void check(bool ok) {
    if (!ok) throw std::invalid_argument("invalid or unsupported geometric image request");
}

std::size_t count(const std::string& arg) {
    std::size_t n = 0;
    const auto end = arg.data()+arg.size();
    auto result = std::from_chars(arg.data(), end, n);
    check(result.ec == std::errc{} && result.ptr == end && n > 0);
    return n;
}

double real(const std::string& arg) {
    std::istringstream in(arg);
    in.imbue(std::locale::classic());
    double v;
    check((in >> v) && in.eof() && std::isfinite(v));
    return v;
}

struct Request {
    std::size_t nx=64, ny=64, batch=65536, rays=0;
    double width=0, height=0, cx=0, cy=0, wavelength=0;
    bool blocking=true, large=false;
    std::string source, direction="both";

    explicit Request(const std::vector<std::string>& args) {
        for (std::size_t i=0; i<args.size(); ++i) {
            const auto& arg = args[i];
            auto next = [&]() -> const std::string& { return args.at(++i); };
            if (arg=="--bins") { nx=count(next()); ny=count(next()); }
            else if (arg=="--size-mm") {
                width=real(next()); height=real(next());
                check(width > 0 && height > 0);
            } else if (arg=="--center-mm") { cx=real(next()); cy=real(next()); }
            else if (arg=="--source") {
                source=next();
                check(!source.empty() && source.front()!='-');
            } else if (arg=="--wavelength-nm") {
                wavelength=real(next());
                check(wavelength > 0);
            } else if (arg=="--direction") direction=next();
            else if (arg=="--rays") rays=count(next());
            else if (arg=="--batch-size") batch=count(next());
            else if (arg=="--allow-large") large=true;
            else if (arg=="--no-blocking") blocking=false;
            else check(false);
        }
        check(batch<=2147483647 && nx<=16384 && ny<=16384 && nx*ny<=1048576);
        check(direction=="both" || direction=="forward" || direction=="backward");
    }
};

void accumulate(Scene& scene, const Request& req, Image& image, std::size_t workers) {
    LaunchBatches batches(scene,req.rays,5000000,req.large,req.blocking,workers);
    auto src = std::find_if(scene.sources.begin(),scene.sources.end(),[&](const auto& s) {
        return (req.source.empty() || req.source==s.name) &&
               (!req.wavelength || req.wavelength==s.wavelength_nm);
    });
    check(src!=scene.sources.end());
    batches.params.sink = &image;
    batches.run(scene,req.batch,[&](auto first, auto stop, const auto& rays, const auto& params) {
        // Transport IDs are local. Select the intersection with the requested source.
        auto low = req.source.empty() ? 0 : src->first_ray;
        auto high = req.source.empty() ? batches.total : src->first_ray+src->count;
        image.first = std::clamp(low,first,stop)-first;
        image.stop = std::clamp(high,first,stop)-first;
        auto result = om::transport::trace(rays,scene.packed,params);
        check(!result.ray_limit && !result.stopped_at_bounce_limit);
    });
}
} // namespace

std::string geometric_image(Scene&& scene, const std::string& detector,
                            const std::vector<std::string>& options, std::size_t workers, double pupil) {
    Request req(options);
    auto& p = scene.packed;
    auto it = std::find(p.names.begin(), p.names.end(), detector);
    check(it != p.names.end());
    auto k = it-p.names.begin();
    auto* f = p.sf.data()+k*NF;
    auto* ints = p.si.data()+k*NI;
    for (std::size_t i=I_SP; i<p.si.size(); i+=NI) check(p.si[i]<=1);
    check(ints[I_KIND]==KIND_DETECTOR || ints[I_KIND]==KIND_MONITOR);
    auto recorded = ints[I_KIND]==KIND_DETECTOR ? 1 : p.monitor_direction[k];
    auto direction = req.direction=="both" ? recorded : req.direction=="forward" ? 1 : -1;
    check(!recorded || recorded==direction);
    if (!req.width) {
        check(ints[I_SHAPE]==-1 || ints[I_SHAPE]==0);
        req.width = 2*f[ints[I_SHAPE]==0 ? AP0 : APRAD];
        req.height = 2*f[ints[I_SHAPE]==0 ? AP1 : APRAD];
    }
    std::vector<double> x(req.nx+1), y(req.ny+1);
    image_edges(req.cx,req.width,req.nx,x.data());
    image_edges(req.cy,req.height,req.ny,y.data());
    double dx=req.width/req.nx, dy=req.height/req.ny, area=dx*dy;
    check(area>0 && std::isfinite(area));
    std::vector<double> pixels(req.nx*req.ny);
    Image image;
    image.surface = k;
    image.direction = direction;
    image.wavelength = req.wavelength;
    image.grid = {{x.data(),req.nx,true},{y.data(),req.ny,true},pixels.data()};
    if (pupil) ordered_image(scene, pupil, req.source, image, req.rays ? req.rays : 200, req.batch, workers);
    else accumulate(scene, req, image, workers);
    auto [binned, peak] = normalize_image(pixels.data(), pixels.size(), area);
    double excluded = image.excluded.value();
    check(std::isfinite(peak) && std::isfinite(binned+excluded));

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << R"({"diagnostics":[],"model":"geometric","detector":)" << quote(detector)
        << R"(,"source":)" << (req.source.empty() ? "null" : quote(req.source)) << R"(,"wavelength_nm":)";
    if (req.wavelength) out << req.wavelength; else out << "null";
    out << R"(,"direction":)" << quote(req.direction) << R"(,"effective_direction":)"
        << quote(direction>0 ? "forward" : direction<0 ? "backward" : "both")
        << R"(,"frame":{"origin_mm":[)" << f[O] << ',' << f[O+1] << ',' << f[O+2] << ']';
    for (int a=0; a<3; ++a)
        out << ',' << quote(a==0 ? "x_axis" : a==1 ? "y_axis" : "normal") << ":["
            << f[R0+a] << ',' << f[R0+a+3] << ',' << f[R0+a+6] << ']';
    out << R"(},"bins":[)" << req.nx << ',' << req.ny << R"(],"size_mm":[)" << req.width << ',' << req.height
        << R"(],"center_mm":[)" << req.cx << ',' << req.cy << R"(],"pixel_size_mm":[)" << dx << ',' << dy
        << R"(],"selected_power":)" << binned+excluded << R"(,"binned_power":)" << binned
        << R"(,"excluded_power":)" << excluded << R"(,"peak_power_per_mm2":)" << peak
        << R"(,"irradiance_per_mm2":[)";
    for (std::size_t i=0; i<pixels.size(); ++i) {
        if (i) out << ',';
        if (!(i%req.nx)) out << '[';
        out << pixels[i];
        if ((i+1)%req.nx==0) out << ']';
    }
    out << "]}";
    return out.str();
}

std::string physical_image(const Value& root, Records& records, const std::string& detector,
                           const std::vector<std::string>& options, std::size_t workers) {
    std::size_t n=512,padding=2,limit=0;
    std::string source,solver="auto";
    std::map<std::string,double> planes;
    double width=0,target=0,tolerance=0;
    for (std::size_t i=0;i<options.size();i+=2) {
        const auto& key=options[i];
        const auto& arg=options.at(i+1);
        if (key=="--source") source=arg;
        else if (key=="--samples") n=count(arg);
        else if (key=="--padding") padding=count(arg);
        else if (key=="--tolerance") { tolerance=real(arg); check(tolerance>0 && tolerance<1); }
        else if (key=="--max-samples") limit=count(arg);
        else if (key=="--width-mm") { width=real(arg); check(width>0); }
        else if (key=="--output-width-mm") { target=real(arg); check(target>0); }
        else if (key=="--plane-width-mm") {
            auto pos=arg.rfind('=');
            check(pos!=std::string::npos && pos>0);
            const double w=real(arg.substr(pos+1));
            check(w>0 && planes.emplace(arg.substr(0,pos),w).second);
        } else if (key=="--solver") solver=arg;
        else check(false);
    }
    check(n>=8 && n<=2048 && padding<=2048/n && !source.empty());
    check(tolerance || !limit);
    if (tolerance && !limit) limit=2048/padding;
    check(!limit || (n<limit && limit<=2048/padding));
    check(planes.empty() || (target && (solver=="auto" || solver=="scaled")));
    const auto& sources=root.get("sources").list();
    check(sources.size()==1 && !sources[0].has("linewidth_mhz") && !sources[0].has("linewidth_nm")
          && sources[0].num("rays",1)<=36000);
    auto scene=build_scene(root,records);
    if (root.has("optimize")) validate_plan(root,scene);
    const auto& s=scene.sources.at(0);
    check(s.name==source && (s.type=="gaussian" || s.type=="collimated") && s.power>0);
    physical::Train train(scene,detector,workers);
    const auto& route=train.routes.front();
    const auto& receiver=*train.faces[train.detector].el;
    double diameter=0;
    std::set<std::string> groups;
    bool lenses=true;
    for (auto [k,reflect]:route) if (k!=train.detector) {
        const auto& face=train.faces[k];
        diameter=std::max(diameter,face.el->diameter);
        groups.insert(face.el->name);
        lenses &= face.kind()==physics::KIND_REFRACT;
    }
    const bool gaussian=s.type=="gaussian";
    auto beam=field::gaussian_beam(s.wavelength_nm,s.waist_diameter,s.waist_position);
    if (solver=="auto") {
        solver=target ? "scaled" : "angular_spectrum";
        if ((!width || target) && planes.empty() && gaussian && lenses && !receiver.mode_radii.empty()) {
            if (groups.size()==2 && !s.waist_position && diameter>64*s.waist_diameter &&
                    physical::dot3(physical::minus(train.faces[route.front().first].position(),s.position),s.axis)>=10*beam[2])
                solver="surface";
            if (groups.size()==1 && 2*beam[3]>128*receiver.mode_radii.at(s.wavelength_nm) && 4*beam[3]<diameter)
                solver="surface";
        }
    }
    if (solver=="surface") {
        if (!width) width=1.1*diameter;
    } else {
        check((solver=="scaled" && target) || (solver=="angular_spectrum" && !target));
        if (!width) {
            width=gaussian ? 8*beam[3] : 2*s.waist_diameter;
            // A single Gaussian route through ideal faces may need independent
            // windows. Defer automatic planning unless the path is unambiguous.
            check(!gaussian || train.routes.size()>1 || std::any_of(route.begin(),route.end(),[&](const auto& r){
                auto type=train.faces[r.first].kind();
                return type==physics::KIND_REFRACT || type==physics::KIND_SPLIT;
            }));
        }
    }
    check(width>0 && std::isfinite(width) && std::isfinite(target));
    physical::Refinement refinement(tolerance,limit);
    for (;;) {
        auto report=physical::Propagation(train,n,padding,workers,width,target).run(solver,planes,refinement);
        if (!refinement.next) return report;
        n=refinement.next;
    }
}
} // namespace optomech
