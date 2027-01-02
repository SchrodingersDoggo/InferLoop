#include "graph/Graph.h"

#include <stdexcept>

ValueId Graph:: addInput(){
    ValueId id =nextValueId;
    inputIds.push_back(id);
    nextValueId++;
    return id;
}

ValueId Graph::addNode(OpType op,const std::vector<ValueId>& inputs){
    //Validation
    for(ValueId id:inputs){
        if(id>=nextValueId){
            throw std::invalid_argument("Invalid input ID");
        }
    }

    switch (op)
    {
    case OpType::Add:
    case OpType::Subtract:
    case OpType::Hadamard:
    case OpType::MatMul:
        if(inputs.size()!=2){
            throw std::invalid_argument("Binary operation requires two inputs");
        }
        break;
    

    case OpType::ReLU:
        if(inputs.size()!=1){
            throw std::invalid_argument("ReLU requires one input");
        }
        break;
    default:
        throw std::invalid_argument("Unknown operation");
        break;
    }

    ValueId output=nextValueId;
    nodes.push_back({op,inputs,output});
    nextValueId++;

    return output;


}
const std::vector<ValueId>& Graph::getInputIds() const{
    return inputIds;
}
const std::vector<Node>& Graph::getNodes() const{
    return nodes;
}


ValueId Graph::addConstant(const Tensor& tensor){
    ValueId id=nextValueId;
    constants.emplace(id,tensor);
    nextValueId++;

    return id;
}


const std::unordered_map<ValueId, Tensor>& Graph::getConstants() const{
    return constants;
}
