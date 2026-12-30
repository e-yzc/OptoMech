#include "geometric.h"
#include "prescription.h"
#include "launch_batches.h"
#include "irradiance.h"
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
} // namespace optomech
