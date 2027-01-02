#include <iostream>
#include "graph/GraphExecutor.h"

int main() {

   Tensor input({2,2});
   Tensor weights({2,2});
   Tensor bias({2});

    input({0,0})=1;
   input({0,1}) = 2;
    input({1, 0}) = -1;
    input({1, 1}) = 3;

    weights({0, 0}) = 2;
    weights({0, 1}) = -1;
    weights({1, 0}) = 1;
    weights({1, 1}) = 2;

    bias({0}) = -2;
    bias({1}) = -4;



    Graph graph;

    ValueId x = graph.addInput();
    ValueId w = graph.addConstant(weights);
    ValueId b= graph.addConstant(bias);

    ValueId z= graph.addNode(OpType::MatMul,{x,w});
    ValueId y = graph.addNode(OpType::Add, {z,b});
    ValueId output = graph.addNode(OpType::ReLU, {y});
    

    TensorMap inputs={
        {x,input}
    };

    GraphExecutor executor;
    Tensor result= executor.execute(graph,inputs,output);
    result.print();


    return 0;

}