#ifndef GRAPH_H
#define GRAPH_H
#include "core/tensor.h"
#include "graph/Node.h"
#include <unordered_map>


class Graph{

private:
    std::vector<Node>nodes;
    std::vector<ValueId>inputIds;
    ValueId nextValueId=0;
    std::unordered_map<ValueId,Tensor>constants;

public:
    ValueId addInput();
    ValueId addNode(OpType op, const std::vector<ValueId>& inputs);
    ValueId addConstant(const Tensor& tensor);
    const std::unordered_map<ValueId, Tensor>& getConstants() const;
    const std::vector<Node>& getNodes() const;
    const std::vector<ValueId>& getInputIds() const;
};



#endif