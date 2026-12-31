#pragma once

namespace optomech {
// Match the exchange model's three-term Buchdahl fit for Nd/Vd glasses.
// Coefficients from Optiland 0.7.1, BuchdahlDModel (see LICENSE.buchdahl).
template<class T>
inline T buchdahl(T nd,T vd,double d) {
    const double w=d/(1+2.5*d);
    const T u=1/vd;
    const T c1=.004160+nd*(.002330-.003697*nd)+u*(4.462559-4.697604*nd+2.326660*u);
    const T c2=.066434-.037014*nd*nd+u*(-7.636396+5.551013*nd+12.597434*u);
    const T c3=-.032218-.009654*nd*nd+u*(2.230357+1.934983*nd-103.318994*u);
    return nd+w*(c1+w*(c2+w*c3));
}
} // namespace optomech
