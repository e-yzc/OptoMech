// Placement variables, target requirements and scoring for bench_optimize.cpp.
#pragma once

// Writable parameters are in decimal millimetres. Work on exactly the
// six-place grid of the scene writer, including each trial and verification.
double grid(double v) {
    return reported_value(rounded(v));
}

struct Translation {
    string name, axis;
    const Value* token;
    double initial, low, high;
    std::vector<std::pair<size_t,double>> origins;
    size_t variable;
    double factor;
    double displacement(double x) const {
        return x==1 ? high : std::clamp(low+(high-low)*x,low,high);
    }
    double position(double x) const { return grid(initial+factor*displacement(x)); }
};

struct Measure {
    string name;
    bool coverage=false, minimum=false, mean=false, uniform=false, chief=false;
    double bound=0, required=1;
    std::vector<size_t> selected;

    Measure(const Value& v, const Scene& scene, bool objective) {
        const auto& sensor=scene.elements.back().name;
        v.keys({"at","measure","aggregation","group_by","weighting","source","sources","name","min","max",
                "min_coverage","require_chief"});
        auto grouping=v.str("group_by","field"), weighting=v.str("weighting","power");
        supported(v.str("at")==sensor && (grouping=="source" || grouping=="field") &&
                  (weighting=="power" || weighting=="uniform"));
        uniform=weighting=="uniform";
        auto kind=v.str("measure");
        coverage=kind=="coverage";
        supported(kind=="rms_radius_mm" || (coverage && !objective));
        if (objective) {
            supported(!v.has("name") && !v.has("min") && !v.has("max"));
            auto aggregation=v.str("aggregation","max");
            mean=aggregation=="mean";
            supported(mean || aggregation=="max");
        } else {
            supported(!v.has("aggregation") && v.has("min")!=v.has("max"));
            name=v.str("name",kind+" at "+sensor);
            minimum=v.has("min");
            bound=v.get(minimum?"min":"max").number();
            supported(bound>=0 && (!coverage || bound<=1));
        }
        supported(!coverage || !(v.has("min_coverage") || v.has("require_chief")));
        required=v.num("min_coverage",1.);
        chief=v.has("require_chief") && v.get("require_chief").boolean();
        supported(required>=0 && required<=1 && !(v.has("source") && v.has("sources")));
        std::vector<string> names;
        if (v.has("source")) names.push_back(v.str("source"));
        if (v.has("sources")) {
            for (const auto& s : v.get("sources").list()) names.push_back(s.text());
            supported(!names.empty());
        }
        for (size_t i=0; i<scene.sources.size(); ++i)
            if (names.empty() || std::find(names.begin(),names.end(),scene.sources[i].name)!=names.end())
                selected.push_back(i);
        supported(!selected.empty() && (names.empty() || selected.size()==names.size()));
    }

    double margin(double x) const {return minimum ? x-bound : bound-x;}
};

struct Variable {
    std::vector<size_t> elements;
    string axis;
    double lo=0,hi=0;
};

struct Target {
    string at,measure,source,reference;
    Point wanted;
    double tolerance;
};

struct Plan {
    std::vector<Variable> variables;
    std::vector<Target> targets;
    std::vector<Measure> rules;
    bool avoid;
    Plan(const Value& root,const Scene& scene) {
        const auto& plan=root.get("optimize");
        const bool scalar=plan.has("objective");
        if (scalar) plan.keys({"variables","objective","constraints","avoid_collisions"});
        else plan.keys({"variables","targets","avoid_collisions"});
        avoid=plan.has("avoid_collisions") && plan.get("avoid_collisions").boolean();
        const auto& vars=plan.get("variables").list();
        supported(!vars.empty() && vars.size()<=32);
        const auto& elements=root.get("elements").list();
        std::set<std::pair<string,string>> seen;
        for (const auto& item:vars) {
            item.keys({"of","vary","min","max","range"});
            auto& variable=variables.emplace_back();
            variable.axis=item.get("vary").text();
            const auto& axis=variable.axis;
            const auto coord=string("xyz").find(axis);
            const bool xyz=axis.size()==1 && coord<3,along=axis=="along_axis";
            const auto& of=item.get("of");
            const size_t names=of.is_list()?of.list().size():1;
            supported(names && (xyz || (names==1 && (along || axis=="yaw_deg" || axis=="pitch_deg"))));
            for (size_t n=0;n<names;++n) {
                const auto name=(of.is_list()?of.list()[n]:of).text();
                auto it=std::find_if(scene.elements.begin(),scene.elements.end(),[&](const auto& e){return e.name==name;});
                supported(it!=scene.elements.end() && seen.emplace(name,axis).second);
                variable.elements.push_back(it-scene.elements.begin());
                const auto& spec=elements.at(variable.elements.back());
                if (!xyz && !along) supported(!spec.has("axis") && spec.has(axis));
                if (item.has("range")) {
                    supported(!item.has("min") && !item.has("max"));
                    variable.hi=item.get("range").number(true);
                    variable.lo=-variable.hi;
                } else {
                    supported(names==1 && !along);
                    const double start=xyz?it->position[coord]:spec.get(axis).number();
                    variable.lo=item.get("min").number()-start;
                    variable.hi=item.get("max").number()-start;
                }
                supported(variable.lo<=0 && variable.hi>=0 && variable.hi>variable.lo && variable.hi-variable.lo<1e9);
            }
        }
        if (scalar) {
            supported(!scene.elements.empty() && scene.elements.back().type=="detector");
            rules.emplace_back(plan.get("objective"),scene,true);
            if (plan.has("constraints"))
                for (const auto& c:plan.get("constraints").list()) rules.emplace_back(c,scene,false);
            return;
        }
        for (const auto& t:plan.get("targets").list()) {
            t.keys({"at","measure","target","tolerance","reference","source"});
            auto& goal=targets.emplace_back();
            goal.at=t.get("at").text();
            auto e=std::find_if(scene.elements.begin(),scene.elements.end(),[&](const Element& el){return el.name==goal.at;});
            supported(e!=scene.elements.end() && (e->type=="detector" || e->type=="monitor"));
            goal.measure=t.get("measure").text();
            const auto& key=goal.measure;
            const bool two=key=="centroid_mm" || key=="tilt_mrad",wavefront=key=="wavefront_rms_waves";
            const bool fraction=key=="coupling" || key=="visibility";
            supported(two || wavefront || fraction || key=="power" || key=="port_power" ||
                      key=="rms_radius_mm" || key=="divergence_rms_mrad");
            if (fraction || key=="port_power") supported(scene.wave);
            if (key=="coupling") supported(!e->mode_radii.empty());
            if (key=="power" || key=="port_power") supported(t.has("target"));
            if (t.has("target")) {
                const auto& a=t.get("target");
                if (a.is_list()) for (const auto& x:a.list()) goal.wanted.push_back(x.number());
                else goal.wanted.push_back(a.number());
            } else goal.wanted.assign(two?2:1,fraction?1.:0.);
            supported(goal.wanted.size()==(two?2:1) && (two || goal.wanted[0]>=0) && (!fraction || goal.wanted[0]<=1));
            goal.tolerance=t.num("tolerance",key=="centroid_mm" || key=="rms_radius_mm" || key=="port_power" ? 1e-3:1e-2);
            supported(goal.tolerance>0 && t.has("reference")==wavefront);
            if (wavefront) {
                goal.reference=t.get("reference").text();
                supported(goal.reference=="focus" || goal.reference=="plane");
            }
            if (t.has("source")) {
                goal.source=t.get("source").text();
                supported(std::any_of(scene.sources.begin(),scene.sources.end(),[&](const Source& s){return s.name==goal.source;}));
            }
        }
        supported(!targets.empty());
    }
};

struct Group {
    double coverage;
    bool chief;
    std::optional<double> radius[2];
};

struct Score {
    Rank rank;
    Point values;
    std::vector<size_t> limiting;
    std::optional<string> diagnostic;
    std::optional<double> objective;

    void measure(const std::vector<Measure>& rules, const std::vector<Group>& groups) {
        double largest=0;
        size_t missing=0;
        Point violations;
        for (const auto& rule : rules) {
            Point rows;
            size_t best=0;
            for (size_t i : rule.selected) {
                const auto& g=groups[i];
                if (!rule.coverage && (g.coverage<rule.required || (rule.chief && !g.chief) || !g.radius[rule.uniform]))
                    break;
                const double value=rule.coverage ? g.coverage : *g.radius[rule.uniform];
                if (!rows.empty() && (rule.minimum ? value<rows[best] : value>rows[best])) best=rows.size();
                rows.push_back(value);
            }
            if (rows.size()!=rule.selected.size()) {++missing; continue;}
            const double value=rule.mean ? sum(0,rows.size(),[&](size_t i){return rows[i];})/rows.size() : rows[best];
            if (&rule==&rules.front()) objective=value;
            else {
                const double excess=std::max(0.,-rule.margin(value))/std::max(1.,rule.bound);
                largest=std::max(largest,excess);
                violations.push_back(excess);
            }
            values.push_back(value);
            limiting.push_back(rule.selected[best]);
        }
        if (missing) rank={2,double(missing),largest};
        else if (largest) {
            double total=0;
            for (double v : violations) total+=v;
            rank={1,largest,total,values.front()};
        } else rank={0,values.front()};
    }
};

// A rotation made of Givens factors keeps multidimensional placement polls
// deterministic without a dependency on a particular QR or random library.
Point placement_basis(size_t n, size_t iteration) {
    Point q(n*n);
    for (size_t i=0; i<n; ++i) q[i*n+i]=1;
    for (size_t i=1; i<n; ++i) {
        const double a=(iteration+i)*2.399963229728653;
        const double c=std::cos(a), s=std::sin(a);
        for (size_t j=0; j<n; ++j) {
            const double x=q[j], y=q[i*n+j];
            q[j]=c*x-s*y; q[i*n+j]=s*x+c*y;
        }
    }
    return q;
}

// libyaml indexes Unicode characters, whereas std::string stores UTF-8 bytes.
// Check each scalar before replacing it. All comments and whitespace survive.
void write_positions(string& text, const std::vector<Translation>& moves, const Point& positions) {
    std::map<size_t,size_t> edits;
    for (size_t i=0; i<moves.size(); ++i)
        if (positions[i]!=moves[i].initial) edits.emplace(moves[i].token->index,i);
    size_t byte=text.compare(0,3,"\xef\xbb\xbf")==0 ? 3 : 0, character=0;
    string output;
    size_t from=0;
    for (const auto& [index,i] : edits) {
        while (character<index && byte<text.size()) {
            do { ++byte; } while (byte<text.size() && (text[byte]&0xc0)==0x80);
            ++character;
        }
        const auto& before=moves[i].token->scalar;
        supported(byte>=from && text.compare(byte,before.size(),before)==0);
        auto after=rounded(positions[i]);
        after.erase(after.find_last_not_of('0')+1);
        if (after.back()=='.') after.pop_back();
        output.append(text,from,byte-from);
        output+=after=="-0" ? "0" : after;
        from=byte+before.size();
    }
    output.append(text,from);
    text.swap(output);
}
