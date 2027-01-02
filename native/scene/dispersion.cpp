#include "scene/records.h"
#include <cmath>
#include <stdexcept>

namespace optomech {
void check_formula(int f, std::size_t n) {
    bool ok = false;
    switch (f) {
        case 1: case 2: case 3: case 5: case 6: ok = n%2 == 1; break;
        case 4: ok = n>=9 && n%2 == 1; break;
        case 7: ok = n>=3; break;
        case 8: ok = n==4; break;
        case 9: ok = n==6; break;
    }
    if (!ok) throw std::invalid_argument("invalid dispersion formula or coefficient count");
}

// refractiveindex.info dispersion formulas 1–9. Call check_formula once per material.
double dispersion(int formula, const std::vector<double>& c, double w) {
    const double w2 = w*w;
    double v = c[0];
    switch (formula) {
        case 1: case 2:
            v += 1;
            for (size_t i=1;i<c.size();i+=2) {
                double r = formula==1 ? c[i+1]*c[i+1] : c[i+1];
                v += c[i]*w2/(w2-r);
            }
            return std::sqrt(v);
        case 3: case 4: case 5:
            if (formula==4) {
                v += c[1]*std::pow(w,c[2])/(w2-std::pow(c[3],c[4]));
                v += c[5]*std::pow(w,c[6])/(w2-std::pow(c[7],c[8]));
            }
            for (size_t i=formula==4 ? 9 : 1;i<c.size();i+=2)
                v += c[i]*std::pow(w,c[i+1]);
            return formula==5 ? v : std::sqrt(v);
        case 6:
            v += 1;
            for (size_t i=1;i<c.size();i+=2) v += c[i]/(c[i+1]-std::pow(w,-2.));
            return v;
        case 7: {
            const double r = 1/(w2-0.028);
            v += c[1]*r;
            v += c[2]*r*r;
            for (size_t i=3;i<c.size();++i) v += c[i]*std::pow(w,2.*(i-2));
            return v;
        }
        case 8:
            v += c[1]*w*w/(w2-c[2]);
            v += c[3]*w*w;
            return std::sqrt((1+2*v)/(1-v));
        case 9:
            v += c[1]/(w2-c[2]);
            v += c[3]*(w-c[4])/((w-c[4])*(w-c[4])+c[5]);
            return std::sqrt(v);
        default: throw std::invalid_argument("unknown dispersion formula");
    }
}
}
