#pragma once

#include "sequential/ordered_tangent.h"
#include "core/parallel.h"
#include <functional>

namespace om::ordered {
using Column=std::vector<double>;
// A panel contains the residual followed by scaled, contiguous columns.
using PanelConsumer=std::function<void(std::size_t,std::size_t,const double*)>;
using Replay=std::function<void(const PanelConsumer&)>;

// Traverse the same reduction tree as reduction::dot, even when a field
// boundary falls inside a leaf. Hold only a carry tile and the unpaired
// products on the left spine. Each worker owns complete Gram entries.
class NormalTree {
    static constexpr std::size_t tile=4096;
    const std::size_t n,workers;
    const bool gram;
    struct Node { std::size_t count,depth; };
    std::vector<Node> leaves;
    std::vector<Column> stack;
    Column carry;
    std::size_t current=0,used=0;

    void partition(std::size_t count,std::size_t depth) {
        if (count<=tile) {
            leaves.push_back({count,depth});
            return;
        }
        const auto left=(count/2)&~std::size_t(7);
        partition(left,depth+1);
        partition(count-left,depth+1);
    }

    void products(const double* data,std::size_t stride) {
        const auto leaf=leaves[current++];
        Column result(gram ? n+n*n : n);
        auto col=[&](std::size_t j){return data+(j+1)*stride;};
        auto row=[&](std::size_t i) {
            result[i]=optomech::reduction::dot(col(i),data,leaf.count);
            if (!gram) return;
            std::size_t j=0;
            for (;j<i;j+=2) {
                auto pair=dot_pair(col(i),col(j),col(j+1),leaf.count);
                result[n+i*n+j]=result[n+j*n+i]=pair.x;
                result[n+i*n+j+1]=result[n+(j+1)*n+i]=pair.y;
            }
            if (j==i) result[n+i*n+i]=optomech::reduction::dot(col(i),col(i),leaf.count);
        };
        parallel_for((n+1)/2,workers,[&](auto first,auto last) {
            for (auto i=first;i<last;++i) {
                row(i);
                if (i!=n-1-i) row(n-1-i);
            }
        });
        if (stack.size()<=leaf.depth) stack.resize(leaf.depth+1);
        auto level=leaf.depth;
        while (!stack[level].empty()) {
            auto& left=stack[level--];
            for (std::size_t i=0;i<result.size();++i) result[i]=left[i]+result[i];
            left.clear();
        }
        stack[level]=std::move(result);
    }

public:
    NormalTree(std::size_t rows,std::size_t variables,std::size_t threads,bool hessian)
        : n(variables),workers(threads),gram(hessian) { partition(rows,0); }

    // Substitute a different first column to compute just J^T error.
    void add(const double* data,std::size_t rows,const double* error=nullptr) {
        for (std::size_t i=0;i<rows;) {
            const auto count=leaves.at(current).count;
            const auto take=std::min(count-used,rows-i);
            if (!used && take==count && !error) {
                products(data+i,rows);
            } else {
                if (carry.empty()) carry.resize((n+1)*tile);
                for (std::size_t j=0;j<=n;++j) {
                    const auto* src=!j && error ? error : data+j*rows;
                    std::copy_n(src+i,take,carry.data()+j*tile+used);
                }
                used+=take;
                if (used==count) {
                    products(carry.data(),tile);
                    used=0;
                }
            }
            i+=take;
        }
    }

    Column finish() {
        if (used || current!=leaves.size()) throw std::logic_error("Incomplete sequential normal model");
        return std::move(stack.front());
    }
};
} // namespace om::ordered
