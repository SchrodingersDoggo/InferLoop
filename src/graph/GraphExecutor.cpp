#include "graph/GraphExecutor.h"
#include "ops/ReLU.h"
#include <stdexcept>
#include <utility>

Tensor GraphExecutor::executeNode(const Node& node, const TensorMap& values) const{
    const Tensor& a=values.at(node.inputs.at(0));

    switch(node.op){
        case OpType::Add:
            return a+values.at(node.inputs.at(1));
        
        case OpType::Subtract:
            return a-values.at(node.inputs.at(1));
        case OpType::Hadamard:
            return a.hadamard(values.at(node.inputs.at(1)));
        case OpType::MatMul:
            return a.matmul(values.at(node.inputs.at(1)));
        case OpType::ReLU:
            return ReLU(a);
        default:
            throw std::invalid_argument("Unsupported operation");
    }
}

Tensor GraphExecutor::execute(const Graph& graph, const TensorMap& inputs, ValueId outputId) const{
    if(inputs.size()!=graph.getInputIds().size()){
        throw std::invalid_argument("Incorrect input count");

    }

    for(ValueId id:graph.getInputIds()){
        if(inputs.find(id)==inputs.end()){
            throw std::invalid_argument("Missing input tensor");
        }
    }

    TensorMap values=inputs;
    const TensorMap& constants =graph.getConstants();
    values.insert(constants.begin(),constants.end());

    for(const Node& node: graph.getNodes()){
        Tensor result= executeNode(node,values);
        values.emplace(node.output, std::move(result));
    }

    if(values.find(outputId)==values.end()){
        throw std::invalid_argument("Invalid output ID");
    }

    return values.at(outputId);
}