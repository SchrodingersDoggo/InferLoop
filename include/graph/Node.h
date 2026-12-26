#ifndef NODE_H
#define NODE_H 


#include<vector>
#include<cstddef>

using ValueId=std::size_t;


enum class OpType{
    Add,
    Subtract,
    Hadamard,
    MatMul,
    ReLU

};

struct Node{
    OpType op;
    std::vector<ValueId>inputs;
    ValueId output;
};
#endif