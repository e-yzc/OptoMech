#pragma once
#include "reports/report.h"
#include "tracing/geometric.h"
#include "scene/wave_scene.h"
#include "reports/report_format.h"

namespace optomech::report_detail {
using std::size_t;
using std::string;
using Hit = om::transport::Hit;
using Rows = std::vector<const Hit*>;
using Suggestions = std::map<string,std::vector<string>>;

void fit_wavefront(RayReport&,size_t,const double* x,const double* y,const double* direction,
                   const double* power,const double* opl,double nm,bool plane,
                   std::vector<double>* deviations=nullptr);
string detector_summary(const Rows&,const Scene&,const Element&,const SourceWaves&,double pixel,
                        std::vector<string>& notes);

inline double square(double x) {return x*x;}
inline double length(const Vec& a,const Vec& b) {
    return std::sqrt(square(a[0]-b[0])+square(a[1]-b[1])+square(a[2]-b[2]));
}
string coordinate(const Vec&);
double distance(const Vec& p,const Vec& a,const Vec& b);
string opening(const Value&,const Element&);
void require_disjoint(const Scene&,const std::vector<Value>&,double travel=0.);
Scene inline_scene(Value&,Records&,int rays,bool report=false,bool allow_large=false,bool viewer=false);

string xy(const mech::XY&,int digits=9);
string piece(const om::transport::Packed&,size_t);
string blocker_label(const om::transport::Packed&,size_t);
void clearance_advice(const Scene&,const om::transport::Segments&,std::vector<string>& notes);
string support_advice(const Scene&,const om::transport::Segments&,size_t,const Suggestions&);
void bench_json(std::ostream&,const Scene&,Records&,std::vector<string>& notes,Suggestions&);
void collision_report(std::ostringstream&,const Scene&,Records&,std::vector<string>& diagnostics,const Suggestions&);
void band_report(std::ostream&,const Scene&,Records&,std::vector<string>& notes,size_t workers);
} // namespace optomech::report_detail
