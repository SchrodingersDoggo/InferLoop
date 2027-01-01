#ifndef GRAPHEXECUTER_H
#define GRAPHEXECUTER_H


#include "graph/Graph.h"
#include "core/tensor.h"
#include <unordered_map>

using TensorMap = std::unordered_map<ValueId,Tensor>;


class GraphExecutor{
private:
    Tensor executeNode(const Node& node, const TensorMap& values) const;
public:
    Tensor execute(const Graph& graph,const TensorMap& inputs, ValueId outputId) const;
};


#endif